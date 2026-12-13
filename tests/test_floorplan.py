import copy
from dataclasses import replace
from math import ceil, pi, sqrt
from pathlib import Path
from re import escape

import pytest
import yaml

from model_fixtures import compact_decode
from noblewoods.cli import main
from noblewoods.design import _hardware, inspect_config
from noblewoods.evaluate import with_staging
from noblewoods.fabric import compile_fabric
from noblewoods.floorplan_def import import_floorplan
from noblewoods.floorplan import Rect
from noblewoods.floorplan_routes import Wire, size_wires
from noblewoods.floorplan_traffic import panel_payloads, placed_link_service
from noblewoods.mappers.base import LevelTraffic, link_path
from noblewoods.memory_completion import memory_paths
from noblewoods.presets import HW_DIR

from test_serving_invariants import model, stage


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def box(x, y, width, height, **options):
    return dict(x_mm=x, y_mm=y, width_mm=width, height_mm=height, **options)


def hardware(two=True):
    data = yaml.safe_load((HW_DIR / "fabric_hbm.yaml").read_text())
    data["system"] = {"packages": 1, "ranks_per_package": 1}
    data["logic"]["array_count"] = 2 if two else 1
    local, _, hbm = data["tiers"]
    data["tiers"] = [local, hbm]
    local.update(regions=1, size="2MiB")
    hbm["instances"] = 1
    length = sqrt(840) / 2
    start = 1 + length
    blocks = {
        "phy/hbm/0": box(0, 8, 1, 12, side="west", source="Study depth.",
                         channel_groups=[{"channels": 16, "pin_mm": [1, 6]}]),
        "array/0": box(start, 6, 8, 8, pins={"bus": [0, 8]}),
        "sram/local/0/0": box(start - 4, 12, 4, 7, pins={"bus": [4, 2]}),
    }
    if two:
        blocks["array/1"] = box(start, 14, 8, 8, pins={"bus": [0, 0]})
    data["floorplan"] = {
        "dies": {"logic": {"width_mm": 840 / 26, "height_mm": 26, "blocks": blocks}},
        "package": {"width_mm": 54, "height_mm": 26, "ranks": [{
            "dies": {"logic": {"x_mm": 15, "y_mm": 0}},
            "devices": {"hbm/0": box(0, 9, 11, 10, side="east")},
        }]},
    }
    return data


def placed_routes(hw, family):
    return [row for row in hw.meta["fabric"]["floorplan"]["routes"] if row["family"] == family]


def open_single_bank_edges(raw):
    # 22 mm of block edge can pass 13,750 lanes at 0.8 µm pitch
    # and half the tracks. Preserve the original absolute pins.
    blocks = raw["floorplan"]["dies"]["logic"]["blocks"]
    raw["dies"][0]["edge_fraction"] = 1
    blocks["phy/hbm/0"].update(y_mm=3, height_mm=22,
                              channel_groups=[{"channels": 16, "pin_mm": [1, 11]}])
    blocks["array/0"].update(y_mm=3, height_mm=22, pins={"bus": [0, 11]})


def test_equal_boundaries_and_read_window():
    raw = hardware(two=False)
    raw["clock_domains"] = {"mode": "shared"}
    open_single_bank_edges(raw)
    placed = compile_fabric(raw)
    derived = compile_fabric({key: value for key, value in raw.items() if key != "floorplan"})
    assert placed.memory[0] == derived.memory[0]
    assert placed.memory[-1].area_mm2 == 11 * 10
    assert derived.memory[-1].area_mm2 == 10.975**2
    assert replace(placed.memory[-1], area_mm2=derived.memory[-1].area_mm2) == derived.memory[-1]
    assert "local_sram_gap" not in placed.links
    for name in ("hbm_attachment", "logic_controller_to_bank"):
        actual, old = placed.link(name), derived.link(name)
        for field in ("latency_ns", "bandwidth_bytes_per_s", "energy_pj_per_bit", "lanes", "leakage_w_per_lane"):
            assert getattr(actual, field) == pytest.approx(getattr(old, field))
    assert placed.meta["residency"]["controller_buffer_bytes"] == derived.meta["residency"]["controller_buffer_bytes"]
    traffic = {"hbm": {"weights": LevelTraffic(read_bytes=128)}}
    nominal = memory_paths(derived, traffic)
    explicit = memory_paths(placed, traffic)
    assert explicit == nominal


def test_unequal_mixed_waves_and_idle_slot():
    hw = compile_fabric(hardware())
    name = "logic_controller_to_bank"
    branches = hw.meta["floorplan_branches"][name]
    # Hand-computable lab rates and energies make the skew's two effects independent.
    for row, rate, energy in zip(branches, (8, 4), (1, 3)):
        row.update(bandwidth_bytes_per_s=rate, idle_w=0.25)
        row["link_model"].update(energy_pj_per_bit=energy, fixed_pj_per_bit=energy,
                                 switching_pj_per_toggle=0.0, activity=0.5)
    def access(n):
        return {"hbm": {"tensor": LevelTraffic(read_bytes=n)}}
    def charge(runs, total):
        return placed_link_service(hw, access(total), panel_payloads(hw, (runs,)),
                                   energy_activity=lambda _, __, alpha: alpha)
    # Each short read needs one 8 B command on its own branch.
    for left, right, service, energy in [(8, 4, 3, 416), (4, 8, 4, 480)]:
        seconds, joules = charge(((access(left), 1), (access(right), 1)), 12)
        assert seconds[name] == service
        assert joules[name] == pytest.approx(energy * 1e-12)
    seconds, joules = charge(((access(8), 1),), 8)
    assert seconds[name] == 2
    assert joules[name] == pytest.approx(128e-12)
    assert sum(row["idle_w"] for row in branches) == 0.5
    seconds, joules = charge(((access(8), 20),), 160)
    assert seconds[name] == 40
    assert joules[name] == pytest.approx(5120e-12)
    seconds, _ = placed_link_service(hw, {"local": {"other": LevelTraffic(read_bytes=8)}},
                                     panel_payloads(hw, (((access(8), 1),),)))
    assert name not in seconds


def test_region_gap_both_staging_visits():
    raw = hardware()
    raw["floorplan"]["dies"]["logic"]["blocks"]["sram/local/0/0"]["pins"]["bus"] = [0, 2]
    hw = compile_fabric(raw)
    gap = "local_sram_gap"
    home = {"hbm": {"state": LevelTraffic(read_bytes=64, write_bytes=32)}}
    solo = memory_paths(hw, home, bank_slot=0)
    assert all(not any(gap in stage.name for stage in path.stages) for path in solo)
    raw["tiers"][1].update(staged_through=["local"], staging_buffer_bytes={"local": "64KiB"})
    staged_hw = compile_fabric(raw)
    staged = with_staging(staged_hw, home)
    for path in memory_paths(staged_hw, staged, bank_slot=0):
        labels = [stage.name for stage in path.stages]
        assert labels.index(f"write {gap}") < labels.index(f"request {gap}") < labels.index(f"return {gap}")
        if path.direction == "read":
            assert labels.index("hbm read data") < labels.index(f"write {gap}")
        else:
            assert labels.index(f"return {gap}") < labels.index("hbm write data")
    _, energy = placed_link_service(staged_hw, staged, (), energy_activity=lambda _, __, alpha: alpha)
    assert energy[gap] == pytest.approx(96 * 3 * 8e-12 * staged_hw.link(gap).energy_pj_per_bit)
    detail = staged_hw.meta["fabric"]["memory"]["local"]
    assert detail["controller_path_bytes_per_s"] == pytest.approx(detail["sram_gap_port_bytes_per_s"] / 2)
    assert staged_hw.meta["fabric"]["memory"]["hbm"]["bandwidth"]["staging_bytes_per_s"] == pytest.approx(
        min(staged_hw.memory[0].bandwidth_bytes_per_s / 2, detail["sram_gap_port_bytes_per_s"] / 3))


def test_local_memory_gap_and_carrier_order():
    raw = hardware()
    raw["floorplan"]["dies"]["logic"]["blocks"]["sram/local/0/0"]["pins"]["bus"] = [2, 2]
    local = copy.deepcopy(raw)
    local["tiers"].pop()
    local["floorplan"].pop("package")
    del local["floorplan"]["dies"]["logic"]["blocks"]["phy/hbm/0"]
    local_hw = compile_fabric(local)
    assert local_hw.memory[0].request_path == ("local_sram_gap",)
    assert [row["length_mm"] for row in placed_routes(local_hw, "SRAM gap")] == [2, 2]
    raw["dies"].append({"name": "carrier", "role": "io", "node": "freepdk45", "area_mm2": 840})
    raw["carrier_link"] = {"host": "carrier", "attachment": "hybrid_sram_short", "window_mm2": 1}
    placement = raw["floorplan"]
    logic = placement["dies"]["logic"]
    carrier_sram = logic["blocks"].pop("sram/local/0/0")
    raw["tiers"][0]["host"] = "carrier"
    raw["tiers"].insert(0, {**raw["tiers"][0], "name": "queue", "host": "logic"})
    logic["blocks"]["sram/queue/0/0"] = carrier_sram
    bond = box(4, 5, 1, 1)
    logic["blocks"]["bond/carrier"] = bond
    placement["dies"]["carrier"] = {"width_mm": 840 / 26, "height_mm": 26, "blocks": {
        "bond/carrier": bond, "sram/local/0/0": carrier_sram,
    }}
    # The carrier source and SRAM have separate legs to the shared compute bond bus.
    phy = logic["blocks"].pop("phy/hbm/0")
    placement["dies"]["carrier"]["blocks"]["phy/hbm/0"] = phy
    raw["tiers"][2]["host"] = "carrier"
    rank = placement["package"]["ranks"][0]
    rank["dies"]["carrier"] = {"x_mm": 15, "y_mm": 0, "layer": 1}
    rank["devices"]["hbm/0"]["layer"] = 1
    raw["tiers"].pop(0)
    del logic["blocks"]["sram/queue/0/0"]
    hw = compile_fabric(raw)
    assert link_path(hw.memory[0]) == ("local_sram_gap", "carrier_bond", "logic_controller_to_bank")
    assert link_path(hw.memory[1]) == ("hbm_attachment", "carrier_controller_to_bank",
                                      "carrier_bond", "logic_controller_to_bank")
    controller = placed_routes(hw, "controller")
    assert [row["host"] for row in controller].count("logic") == 2
    assert [row["host"] for row in controller].count("carrier") == 1
    assert len([row for row in placed_routes(hw, "SRAM gap") if row["host"] == "carrier"]) == 1
    rank["dies"]["carrier"]["layer"] = 2
    rank["devices"]["hbm/0"]["layer"] = 2
    with pytest.raises(ValueError, match="bond needs adjacent layers and 1 mm² projected overlap"):
        compile_fabric(raw)


def test_propagation_track_energy_and_read_window_boundary():
    raw = hardware()
    raw["clock_domains"] = {"mode": "shared"}
    near = compile_fabric(raw)
    rank = raw["floorplan"]["package"]["ranks"][0]
    rank["dies"]["logic"]["x_mm"] += 4
    far = compile_fabric(raw)
    from noblewoods.package_wires import budgets
    from silicon.links import characterize_link
    from silicon.tech import load_tech

    # Supply an independent lumped contact to the lane reference at the standard pitch.
    pitch = 73
    bump = budgets()["microbump"]
    diameter = pitch * bump["pad_to_pitch"]
    resistance = 0.01678 * bump["conductor_height_um"] / (pi * diameter**2 / 4) + bump["contact_ohm"]
    capacitance = bump["ground_ff"] + 4 * (bump["adjacent_ff"] + bump["diagonal_ff"])
    tech = load_tech("45nm")
    tech = replace(tech, interposer=replace(tech.interposer, bump_c_ff=capacitance, bump_r_ohm=resistance))

    for hw in (near, far):
        tier = hw.meta["fabric"]["memory"]["hbm"]
        route = tier["route_mm"]
        lane = characterize_link("hbm", tech, "interposer_25d", length_mm=route,
                                 bump_pitch_um=pitch, clock_ghz=5.6, activity=0.5)
        assert hw.link("hbm_attachment").energy_pj_per_bit == pytest.approx(lane.energy_pj_per_bit)
        assert hw.link("hbm_attachment").latency_ns == pytest.approx(lane.latency_ns + route * 2 / 299.792458)
    assert far.link("hbm_attachment").energy_pj_per_bit > near.link("hbm_attachment").energy_pj_per_bit
    before = near.meta["residency"]["controller_buffer_bytes"]["local"]
    after = far.meta["residency"]["controller_buffer_bytes"]["local"]
    # This propagation change still arrives before the same receiving edge.
    assert after == before
    rank["dies"]["logic"]["x_mm"] -= 4
    boundary = hardware(two=False)
    boundary["clock_domains"] = {"mode": "shared"}
    boundary["timing_pipeline"] = "buffered"
    boundary["tiers"][0].update(size="56KiB", active_banks_per_region=8)
    blocks = boundary["floorplan"]["dies"]["logic"]["blocks"]
    blocks["array/0"].update(x_mm=1)
    blocks["sram/local/0/0"].update(x_mm=10, pins={"bus": [0, 2]})
    accepted = compile_fabric(boundary)
    window = accepted.meta["fabric"]["memory"]["hbm"]["read_window"]
    assert 0 < window["reserved_bytes"] <= 56 * 1024
    assert window["reserved_bytes"] == window["transaction_bytes"] * window["minimum_outstanding_transactions"]
    blocks["array/0"]["x_mm"] += 1
    boundary["tiers"][0]["size"] = "64KiB"
    extended = compile_fabric(boundary).meta["fabric"]["memory"]["hbm"]["read_window"]
    assert window["reserved_bytes"] <= 56 * 1024 < extended["reserved_bytes"]
    boundary["tiers"][0]["size"] = "56KiB"
    with pytest.raises(ValueError, match="local needs .* B .*only 57344 B installed"):
        compile_fabric(boundary)
    blocks = raw["floorplan"]["dies"]["logic"]["blocks"]
    blocks["array/1"]["pins"]["bus"] = [8, 0]
    raw["tiers"][0]["size"] = "2MiB"
    other = compile_fabric(raw)
    route = placed_routes(other, "controller")[1]
    old = placed_routes(near, "controller")[1]
    assert route["track_area_mm2"] / route["lane_count"] > old["track_area_mm2"] / old["lane_count"]
    assert route["energy_pj_per_bit"] > old["energy_pj_per_bit"]


@pytest.mark.parametrize(("mutation", "message"), [
    (lambda raw, die, blocks, rank: blocks.pop("array/1"), "unplaced .*array/1"),
    (lambda raw, die, blocks, rank: blocks.update({"array/3": box(1, 1, 1, 1)}), "unknown .*array/3"),
    (lambda raw, die, blocks, rank: blocks["array/0"].update(array={"columns": 2, "rows": 1, "pitch_mm": [8, 0]}),
     "array/1: duplicate block"),
    (lambda raw, die, blocks, rank: blocks["array/1"].update(x_mm=40), "array/1: outside die"),
    (lambda raw, die, blocks, rank: blocks["array/1"].update(y_mm=11), "array/0 and array/1 overlap by"),
    (lambda raw, die, blocks, rank: blocks["array/1"].update(width_mm=1), "array/1: block provides"),
    (lambda raw, die, blocks, rank: blocks["array/1"].update(width_mm=True), "array/1.width_mm.*positive"),
    (lambda raw, die, blocks, rank: blocks["array/1"].update(width_mm=float("inf")), "array/1.width_mm.*finite"),
    (lambda raw, die, blocks, rank: blocks["array/1"].update(width_mm=10**500), "array/1.width_mm.*finite"),
    (lambda raw, die, blocks, rank: die.update(width_mm=42, height_mm=20), "exceeds the .* reticle field"),
    (lambda raw, die, blocks, rank: blocks["phy/hbm/0"].update(source=""), "source: state .* PHY block depth"),
    (lambda raw, die, blocks, rank: blocks["phy/hbm/0"].update(x_mm=1), "side: PHY block and external pin"),
    (lambda raw, die, blocks, rank: blocks["phy/hbm/0"].update(
        height_mm=4, channel_groups=[{"channels": 16, "pin_mm": [1, 2]}]), r"needs 4\.77867 mm contiguous shoreline"),
    pytest.param(lambda raw, die, blocks, rank: blocks["phy/hbm/0"].update(width_mm=0.5,
        channel_groups=[{"channels": 16, "pin_mm": [0.5, 6]}]), None,
        id=r"<lambda>-6 mm², requires 10\.419"),
    (lambda raw, die, blocks, rank: rank["devices"]["hbm/0"].update(
        width_mm=6, height_mm=11), r"needs a 7\.084 × 8\.828 mm device landing"),
    (lambda raw, die, blocks, rank: die.update(height_mm=29), "width × height is .* die declares"),
    (lambda raw, die, blocks, rank: raw["dies"][0].update(area_mm2=851), "above the 850.*outline limit"),
    (lambda raw, die, blocks, rank: rank["devices"]["hbm/0"].update(width_mm=6), r"block provides .* requires 62\.5376"),
    (lambda raw, die, blocks, rank: rank["devices"]["hbm/0"].update(x_mm=4), "stack must face .* clearance"),
    (lambda raw, die, blocks, rank: rank["dies"]["logic"].update(x_mm=23, y_mm=10), "outside package"),
    (lambda raw, die, blocks, rank: raw["floorplan"]["package"].update(width_mm=120), "exceeds the package budget"),
    (lambda raw, die, blocks, rank: raw["tiers"][1].update(length_mm=4), "tiers.hbm.length_mm: conflicts .*hardware.floorplan"),
    (lambda raw, die, blocks, rank: raw["dies"][0].update(controller_length_mm=1), "controller_length_mm: conflicts"),
    (lambda raw, die, blocks, rank: raw["system"].update(wafer_stitch={"x": 1}), "omit the floorplan.*wafer_stitch"),
    (lambda raw, die, blocks, rank: raw["tiers"][0].update(attachment="cache_bridge"),
     "tiers.local.attachment: a placed SRAM region needs on_die"),
])
def test_invalid_geometry(mutation, message):
    raw = hardware()
    die = raw["floorplan"]["dies"]["logic"]
    if message is None:
        # Narrowing the block keeps the absolute pin fixed and preserves the route.
        # JESD238A signal sites occupy a staggered grid plus one circuit cell per site.
        fabric = compile_fabric(raw).meta["fabric"]
        cell_um2 = fabric["link_circuits"]["hbm_attachment"]["routed_lane"]["cell_area_um2_per_lane"]
        required_mm2 = (16 * 120 + 52) * (96 * 110 / 2 + cell_um2) / 1e6
        refusal = f"hardware.floorplan.dies.logic.blocks.phy/hbm/0: block provides 6 mm², requires {required_mm2:g} mm²"
        message = rf"\A{escape(refusal)}\Z"
    mutation(raw, die, die["blocks"], raw["floorplan"]["package"]["ranks"][0])
    with pytest.raises(ValueError, match=message):
        compile_fabric(raw)


def signature(hw):
    return {(r["family"], r.get("bank_slot"), r.get("instance")):
            (r["length_mm"], r["latency_ns"], r["energy_pj_per_bit"])
            for r in hw.meta["fabric"]["floorplan"]["routes"]}


def test_translation_mirror_renaming_and_order():
    raw = hardware()
    expected = signature(compile_fabric(raw))
    plan = raw["floorplan"]
    rank = plan["package"]["ranks"][0]
    rank["dies"]["logic"].update(x_mm=17)
    rank["devices"]["hbm/0"].update(x_mm=2)
    plan["package"]["width_mm"] += 2
    assert signature(compile_fabric(raw)) == expected
    rank["dies"]["logic"]["orientation"] = "FN"
    rank["devices"]["hbm/0"].update(x_mm=51, side="west")
    rank["devices"]["hbm/0"]["x_mm"] = rank["dies"]["logic"]["x_mm"] + 840 / 26 + 4
    plan["package"]["width_mm"] = 65
    assert signature(compile_fabric(raw)) == expected
    raw["dies"][0]["name"] = "chip"
    rank["dies"]["chip"] = rank["dies"].pop("logic")
    plan["dies"]["chip"] = plan["dies"].pop("logic")
    for tier in raw["tiers"]:
        tier["host"] = "chip"
    raw["tiers"][1]["name"] = "far"
    rank["devices"]["far/0"] = rank["devices"].pop("hbm/0")
    blocks = plan["dies"]["chip"]["blocks"]
    blocks["phy/far/0"] = blocks.pop("phy/hbm/0")
    plan["dies"]["chip"]["blocks"] = dict(reversed(list(blocks.items())))
    assert signature(compile_fabric(raw)) == expected


def test_declaring_directory_and_replacement(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "geometry.yaml").write_text("dies: {logic: {sentinel: base}}")
    (parent / "arch.yaml").write_text("extends: fabric_hbm\nfloorplan: geometry.yaml\n")
    assert _hardware({"extends": "parent/arch.yaml"}, tmp_path)["floorplan"]["dies"]["logic"]["sentinel"] == "base"
    assert _hardware({"extends": "parent/arch.yaml", "floorplan": {"dies": {"other": {}}}},
                     tmp_path)["floorplan"] == {"dies": {"other": {}}}
    row = _hardware({"extends": "fabric_hbm_hybrid_cache"}, tmp_path)
    assert row["_catalog_floorplan_lengths"]["dies.logic.controller_length_mm"] == 8
    supplied = hardware()
    supplied["_catalog_floorplan_lengths"] = {"dies.logic.controller_length_mm": 8}
    supplied["dies"][0]["controller_length_mm"] = 8
    assert "overrides inherited catalog scalar" in compile_fabric(supplied).meta["fabric"]["floorplan"][
        "length_sources"]["dies.logic.controller_length_mm"]


def test_cli_inspection_and_svg(tmp_path, capsys):
    data = EXAMPLES / "design" / "hbm_floorplan_decode.yaml"
    svg, output = tmp_path / "layout.svg", tmp_path / "layout.json"
    assert main(["design", str(data), "--inspect", "--json-out", str(output), "--floorplan-svg", str(svg)]) == 0
    capture = capsys.readouterr()
    plan = yaml.safe_load(output.read_text())["fabric"]["floorplan"]
    for route in plan["routes"]:
        assert (f'{route["length_mm"]:.1f} mm | {route["energy_pj_per_bit"]:.3g} pJ/bit | '
                f'{route["latency_ns"]:.3g} ns') in capture.out
    assert "placement-distance estimate" in capture.out
    assert "<polyline" in svg.read_text()
    assert inspect_config(data)["fabric"]["floorplan"]["model"] == "placement-distance estimate"


def test_lef_def_yields_same_compiled_placement(tmp_path):
    raw = hardware(two=False)
    raw["tiers"].pop()
    raw["floorplan"].pop("package")
    raw["dies"][0]["area_mm2"] = 832
    raw["floorplan"]["dies"]["logic"]["width_mm"] = 32
    single = raw["floorplan"]["dies"]["logic"]["blocks"]
    del single["phy/hbm/0"]
    single["array/0"] = box(8, 6, 8, 8, pins={"bus": [4, 5]})
    single["sram/local/0/0"] = box(17, 6, 4, 7, pins={"bus": [1, 2]})
    lef = tmp_path / "blocks.lef"
    lef.write_text("""VERSION 5.8 ;
MACRO A
  SIZE 8000 BY 8000 ;
  ORIGIN -1000 1000 ;
  PIN P
    PORT
      LAYER M8 ;
      RECT 4900 3900 5100 4100 ;
    END
  END P
END A
MACRO R
  SIZE 7000 BY 4000 ;
  ORIGIN 1000 -1000 ;
  PIN P
    PORT
      LAYER M8 ;
      RECT 900 1900 1100 2100 ;
    END
  END P
END R
END LIBRARY
""")
    layout = tmp_path / "placement.def"
    layout.write_text("""VERSION 5.8 ;
DESIGN placed ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( -1000000 -2000000 ) ( 31000000 24000000 ) ;
COMPONENTS 2 ;
- a A + FIXED ( 7000000 4000000 ) N ;
- r R + PLACED ( 16000000 4000000 ) FW ;
END COMPONENTS
END DESIGN
""")
    mapping = tmp_path / "blocks.yaml"
    mapping.write_text("die: logic\ncomponents:\n  a: {block: array/0, pins: {bus: P}}\n"
                       "  r: {block: sram/local/0/0, pins: {bus: P}}\n")
    result = import_floorplan(layout, lef, mapping)
    assert result == raw["floorplan"]
    assert signature(compile_fabric({**raw, "floorplan": result})) == signature(compile_fabric(raw))
    layout.write_text(layout.read_text().replace("PLACED ( 16000000 4000000 ) FW", "UNPLACED"))
    with pytest.raises(ValueError, match=r"placement.def:7: unplaced DEF component"):
        import_floorplan(layout, lef, mapping)


def test_native_single_bank_equivalence_and_idle_wire():
    from noblewoods.evaluate import evaluate
    from noblewoods.ir import Access, Op, Tensor
    from test_evaluate_helpers import wl_of

    tensors = (Tensor("input", "activation", 64, "bf16"), Tensor("weight", "weight", 64, "bf16"),
               Tensor("output", "activation", 2, "bf16"))
    workload = wl_of([Op("gemm", "matmul", "decode", 64, "bf16",
                         (Access(tensors[0], 64), Access(tensors[1], 64), Access(tensors[2], write_bytes=2)),
                         m=1, n=1, k=32)])
    one = hardware(two=False)
    one["clock_domains"] = {"mode": "shared"}
    open_single_bank_edges(one)
    one.pop("timing_pipeline")
    derived = compile_fabric({key: value for key, value in one.items() if key != "floorplan"})
    options = {"pin": {t.name: "hbm" for t in tensors}, "mapper": "accelforge"}
    plain = evaluate(derived, workload, **options)
    explicit = evaluate(compile_fabric(one), workload, **options)
    assert explicit.ops[0].terms_s == pytest.approx(plain.ops[0].terms_s)
    assert explicit.energy_by_component == pytest.approx(plain.energy_by_component)

    raw = hardware()
    raw["clock_domains"] = {"mode": "shared"}
    raw["floorplan"]["dies"]["logic"]["blocks"]["array/1"]["pins"]["bus"] = [0, 4]
    raw["tiers"][0]["classes"] = ["activation", "weight"]
    short = compile_fabric(raw)
    raw["floorplan"]["dies"]["logic"]["blocks"]["array/1"]["pins"]["bus"] = [0, 8]
    long = compile_fabric(raw)
    first, second = (evaluate(hw, workload, mapper="accelforge", pin={t.name: "local" for t in tensors}).ops[0]
                     for hw in (short, long))
    for op in (first, second):
        assert op.terms_s["link:local_sram_gap"] == 0
        assert op.energy_by_component.get("link:local_sram_gap", 0) == 0
        assert all("local_sram_gap" not in stage["component"] for path in op.memory_completion["paths"]
                   for stage in path["stages"])
    assert first.time_s == pytest.approx(second.time_s)
    assert short.link("local_sram_gap").leakage_w_per_lane > 0


def test_exporter_accepts_generated_and_explicit_rectangles(tmp_path):
    from noblewoods.floorplan_export import generate_floorplan

    raw = hardware(two=False)
    raw.pop("floorplan")
    with pytest.raises(ValueError, match="phy-depths.logic.phy/hbm/0"):
        generate_floorplan(raw, {})
    depths = {"logic": {"phy/hbm/0": {"depth_mm": 3, "source": "Assumed PHY depth."}}}
    plan, explicit, derived = generate_floorplan(raw, depths)
    assert signature(compile_fabric({**raw, "floorplan": plan}))
    assert explicit["floorplan"]["model"] == "placement-distance estimate"
    assert derived["controller_routes"]["logic"]["route_length_mm"] == sqrt(840) / 2

    supplied = hardware(two=False)
    # A narrow rectangle admits the contiguous port along its long side.
    supplied["dies"][0].update(area_mm2=150, edge_fraction=0.38)
    logic = supplied["floorplan"]["dies"]["logic"]
    logic.update(width_mm=10, height_mm=15)
    logic["blocks"]["phy/hbm/0"].update(
        y_mm=5.5, width_mm=2.1, height_mm=5, channel_groups=[{"channels": 16, "pin_mm": [2.1, 2.5]}])
    logic["blocks"]["array/0"].update(x_mm=2.1, y_mm=0, width_mm=7.9, pins={"bus": [0, 8]})
    logic["blocks"]["sram/local/0/0"].update(x_mm=2.1, y_mm=8, pins={"bus": [0, 0]})
    supplied["floorplan"]["package"]["ranks"][0]["devices"]["hbm/0"]["y_mm"] = 3
    _, explicit, derived = generate_floorplan(supplied, {})
    assert explicit["floorplan"]
    assert "unavailable" in derived



def check_serving_geometry(model, tmp_path, capsys, mapper, *, estimate_range=True):
    from noblewoods.design import evaluate_config
    from test_serving_invariants import link

    placement = yaml.safe_load((EXAMPLES / "floorplans" / "hbm.yaml").read_text())
    blocks = placement["dies"]["logic"]["blocks"]
    blocks["serving/pipe"] = blocks.pop("collective/between/0")
    del blocks["collective/between/1"]
    hw = {"extends": "fabric_hbm", "system": {"packages": 1, "ranks_per_package": 1, "between": None},
          "floorplan": placement}
    graph = {
        "pools": {"west": {"hardware": hw}, "east": {"hardware": copy.deepcopy(hw)}},
        "stages": [stage(model, "prompt", "west", "prefill"), stage(model, "decode", "east", "decode")],
        "links": {"pipe": link()},
        "transfers": [{"from": "prompt", "to": "decode", "tensor": "kv_cache", "link": "pipe", "overlap": True}],
        "schedule": {"policy": "pipeline", "requests": {"decode_tokens": 3, "prefill_fraction": 0.5}},
        "options": {"mapper": mapper},
    }
    if not estimate_range:
        graph["options"]["estimate_range"] = False
    inspected = inspect_config(graph)["links"]["pipe"]
    result = evaluate_config(graph)
    tr, = result["transfers"]
    assert tr["length_mm"] == inspected["length_mm"] == 100
    assert tr["source_adapter"] == inspected["endpoints"]["west"]
    assert len(inspected["endpoint_placements"]["west"]["paths"]) == 8
    assert tr["source_adapter"]["route_length_mm"] > 20
    wire_rate = graph["links"]["pipe"]["lanes"] * graph["links"]["pipe"]["lane_gbps"] * 1e9 / 8
    hold = tr["calls_per_request"] * tr["bytes_per_call"] / wire_rate
    completion = tr["calls_per_request"] * tr["messages_per_call"] * tr["latency_s"]
    assert tr["link_seconds_per_request"] == pytest.approx(hold, abs=1e-18)
    assert tr["wire_completion_delay_s_per_request"] == pytest.approx(completion, abs=1e-18)
    assert tr["seconds_per_request"] == pytest.approx(
        tr["source_copy_s_per_request"] + tr["target_copy_s_per_request"] + hold + completion, abs=1e-18)
    file = tmp_path / "graph.yaml"
    file.write_text(yaml.safe_dump(graph))
    svg = tmp_path / "graph.svg"
    assert main(["design", str(file), "--inspect", "--floorplan-svg", str(svg)]) == 0
    assert "serving endpoint serving/pipe" in capsys.readouterr().out
    assert "serving/pipe → array/0" in svg.read_text()
    simulated = copy.deepcopy(graph)
    for row in simulated["stages"]:
        row["workload"].pop("context")
    simulated["schedule"] = {"policy": "pipeline",
                             "requests": {"mix": [{"prompt_tokens": 16, "output_tokens": 2}]},
                             "simulation": {"duration_s": 0.015, "arrival_rates_rps": [200],
                                            "arrival_process": "regular", "max_batch_size": 1},
                             "slo": {"ttft_s": 1, "tpot_s": 1}}
    replay = evaluate_config(simulated)
    assert replay["simulation"]["best"]["slo_attainment"] == 1
    wire_rows = replay["hardware"]["pools"]["west"]["fabric"]["floorplan"]["routes"]
    assert max(row["length_mm"] for row in wire_rows if row["family"] == "serving endpoint") == (
        tr["source_adapter"]["route_length_mm"])
    graph["links"]["pipe"]["endpoint_length_mm"] = {"west": 3}
    with pytest.raises(ValueError, match=r"links.pipe.endpoint_length_mm.west: conflicts"):
        inspect_config(graph)
    graph["links"]["pipe"].pop("endpoint_length_mm")
    for pool in graph["pools"].values():
        pool["package"] = "assembly"
    with pytest.raises(ValueError, match="common package.frame"):
        inspect_config(graph)


def test_serving_geometry_reaches_instant_and_simulated_paths(model, tmp_path, capsys):
    check_serving_geometry(model, tmp_path, capsys, "analytic", estimate_range=False)


def test_openroad_macro_excerpt():
    source = Path(__file__).parent / "fixtures" / "floorplan"
    die = import_floorplan(source / "macros.def", source / "macros.lef", source / "macros.yaml")["dies"]["logic"]
    assert die["width_mm"] == die["height_mm"] == 0.45
    macro = die["blocks"]["array/0"]
    assert (macro["x_mm"], macro["y_mm"], macro["width_mm"], macro["height_mm"]) == (.00894, .008165, .1, .43)
    assert macro["pins"]["bus"] == pytest.approx([.00007, .219965])


@pytest.mark.parametrize(("orientation", "xy"), [
    ("N", (2, 3)), ("S", (8, 17)), ("W", (17, 2)), ("E", (3, 8)),
    ("FN", (8, 3)), ("FS", (2, 17)), ("FW", (3, 2)), ("FE", (17, 8)),
])
def test_lef_def_orientations(orientation, xy):
    from noblewoods.floorplan_def import _offset

    assert _offset(orientation, (10, 20), (2, 3)) == xy


def test_heterogeneous_device_geometry_refused():
    raw = _hardware("fabric_hbm", Path.cwd())
    raw["floorplan"] = yaml.safe_load((EXAMPLES / "floorplans" / "hbm.yaml").read_text())
    raw["floorplan"]["package"]["ranks"][0]["devices"]["hbm/1"]["x_mm"] += 1
    raw["floorplan"]["package"]["width_mm"] += 1
    with pytest.raises(ValueError, match=r"tiers.hbm.length_mm: heterogeneous lengths"):
        compile_fabric(raw)


def test_standalone_unknown_serving_port_and_tier_field(capsys, tmp_path):
    raw = hardware()
    raw["floorplan"]["dies"]["logic"]["blocks"]["serving/ghost"] = box(
        840 / 26 - 1, 0, 1, 1, side="east", source="Study depth.")
    cfg = tmp_path / "design.yaml"
    cfg.write_text(yaml.safe_dump({"hardware": raw}))
    assert main(["design", str(cfg), "--inspect"]) == 2
    first = capsys.readouterr().err.strip().splitlines()
    assert len(first) == 1
    assert "serving/ghost: unknown serving port" in first[0]
    del raw["tiers"][0]["host"]
    cfg.write_text(yaml.safe_dump({"hardware": raw}))
    assert main(["design", str(cfg), "--inspect"]) == 2
    second = capsys.readouterr().err.strip().splitlines()
    assert len(second) == 1
    assert "tiers.local.host" in second[0]


def test_alternating_wave_resource_limits_apply_without_flight():
    from noblewoods.backends.builtin import Fields
    from noblewoods.evaluate import _Kernel, _kernel_terms

    raw = hardware()
    raw["clock_domains"] = {"mode": "shared"}
    raw["tiers"][0]["active_banks_per_region"] = 128
    raw["floorplan"]["dies"]["logic"]["blocks"]["sram/local/0/0"]["pins"]["bus"] = [0, 2]
    hw = compile_fabric(raw)
    home = {"hbm": {"weights": LevelTraffic(read_bytes=200_000)}, "local": {"data": LevelTraffic(read_bytes=150_000)}}
    runs = (({"hbm": {"weights": LevelTraffic(read_bytes=100_000)}}, 2),
            ({"local": {"data": LevelTraffic(read_bytes=75_000)}}, 2))
    kernel = _Kernel("two waves", [], (), fused=False, access=home, placed_panels=panel_payloads(hw, (runs,)))
    seconds, terms, _ = _kernel_terms(hw, kernel, 1.0, True, Fields())
    controller_rate = hw.meta["floorplan_branches"]["logic_controller_to_bank"][0]["bandwidth_bytes_per_s"]
    gap_rate = hw.meta["floorplan_branches"]["local_sram_gap"][0]["bandwidth_bytes_per_s"]
    expected = (100_000 + 100_000 // 32 * 8) / controller_rate + 2 * 75_000 / gap_rate
    assert seconds == pytest.approx(expected)
    assert terms["placed_bank_waves"] == pytest.approx(expected)


def test_sram_command_rounding_for_panel_and_tensor_access():
    raw = hardware(two=False)
    raw["floorplan"]["dies"]["logic"]["blocks"]["sram/local/0/0"]["pins"]["bus"] = [0, 2]
    hw = compile_fabric(raw)

    def access(size):
        return {"local": {"state": LevelTraffic(read_bytes=size)}}

    gap = hw.link("local_sram_gap")
    panels = panel_payloads(hw, (((access(1), 2),),))
    seconds, energy = placed_link_service(hw, access(9), panels, energy_activity=lambda _, __, alpha: alpha)
    # Each one-byte panel read has its own 8 B command. The residual 7 B read gets a third command.
    assert seconds[gap.name] == pytest.approx(33 / gap.bandwidth_bytes_per_s)
    assert energy[gap.name] == pytest.approx(33 * 8e-12 * gap.energy_pj_per_bit)


def test_collective_reports_external_supply_and_endpoint_binding():
    raw = hardware(two=False)
    raw["tiers"].pop()
    raw["floorplan"].pop("package")
    die = raw["floorplan"]["dies"]["logic"]
    del die["blocks"]["phy/hbm/0"]
    die.update(width_mm=24, height_mm=5)
    raw["dies"][0]["area_mm2"] = 120
    raw["tiers"][0]["size"] = "128KiB"
    die["blocks"]["array/0"] = box(1, 1, 15, 4, pins={"network": [15, 3.5]})
    die["blocks"]["sram/local/0/0"] = box(17, 1, 2, 1)
    die["blocks"]["collective/between/0"] = box(0, 0, 12, 1, side="south", source="Study PHY depth.")
    raw["system"].update(packages=2, between={"attachment": "scaleup_board", "host": "logic", "lanes": 64,
                                             "lane_gbps": 45, "links_per_rank": 1, "topology": "ring"})
    hw = compile_fabric(raw)
    delivery = hw.meta["fabric"]["networks"]["between"]["delivery_bandwidth"]
    assert delivery["installed_external_bytes_per_s"] == 360e9
    assert delivery["effective_bytes_per_s"] == pytest.approx(hw.link("fabric_between").bandwidth_bytes_per_s)
    assert delivery["effective_bytes_per_s"] == delivery["endpoint_bytes_per_s"]
    assert delivery["binding"] == "on-die endpoints"


def test_shared_package_coplanar_edges_and_overlap():
    local = hardware(two=False)
    local["tiers"].pop()
    local["floorplan"].pop("package")
    outline = local["floorplan"]["dies"]["logic"]
    del outline["blocks"]["phy/hbm/0"]
    width = outline["width_mm"]
    outline["blocks"]["serving/bridge"] = box(width - 1, 0, 1, 2, side="east", source="Study PHY depth.")
    local["floorplan"]["package"] = {
        "width_mm": 2 * width + 1,
        "height_mm": 26,
        "frame": "shared",
        "ranks": [{"dies": {"logic": {"x_mm": 0, "y_mm": 0}}}],
    }
    right = copy.deepcopy(local)
    pos = right["floorplan"]["package"]["ranks"][0]["dies"]["logic"]
    pos.update(x_mm=width + 1, orientation="FN")
    graph = {
        "pools": {"a": {"hardware": local, "package": "shared"}, "b": {"hardware": right, "package": "shared"}},
        "stages": [{"name": "prefill", "pool": "a"}, {"name": "decode", "pool": "b"}],
        "links": {"bridge": {"attachment": "cache_bridge", "lanes": 8, "lane_gbps": 8}},
        "transfers": [{"from": "prefill", "to": "decode", "link": "bridge", "tensor": "kv_cache"}],
    }
    route = inspect_config(graph)["links"]["bridge"]
    assert route["length_source"] == "placement"
    assert route["length_mm"] == 1
    pos["layer"] = 1
    with pytest.raises(ValueError, match="lateral serving link endpoints need a common layer"):
        inspect_config(graph)
    pos.update(x_mm=0, layer=0)
    with pytest.raises(ValueError, match="a/dies/logic and b/dies/logic overlap"):
        inspect_config(graph)


def test_two_source_groups_follow_address_interleave_to_each_bank():
    raw = hardware()
    raw["tiers"][1]["channel_interleave_bytes"] = 32
    blocks = raw["floorplan"]["dies"]["logic"]["blocks"]
    blocks["phy/hbm/0"]["channel_groups"] = [{"channels": 8, "pin_mm": [1, 4]},
                                             {"channels": 8, "pin_mm": [1, 8]}]
    # Banks have opposite 2 mm legs and opposite 6 mm legs.
    blocks["array/0"].update(x_mm=3, y_mm=4, pins={"bus": [0, 8]})
    blocks["array/1"].update(x_mm=3, y_mm=16, pins={"bus": [0, 0]})
    blocks["sram/local/0/0"].update(x_mm=17, y_mm=12)
    hw = compile_fabric(raw)
    link = "logic_controller_to_bank"
    rows = sorted(placed_routes(hw, "controller"), key=lambda row: (row["bank_slot"], row["from"]))
    assert [row["length_mm"] for row in rows] == [2, 6, 6, 2]
    assert [row["pseudochannel_slots"] for row in rows] == [(0, 16), (16, 32)] * 2

    def access(n):
        return {"hbm": {"tensor": LevelTraffic(read_bytes=n)}}
    # 16 stripes (512 B) on source 0 at each bank. The second bank also
    # receives one stripe (32 B) on source 1. Unused source wires stay installed.
    runs = ((access(512), 1), (access(544), 1))
    seconds, energy = placed_link_service(hw, access(1056), panel_payloads(hw, (runs,)),
                                         energy_activity=lambda _, __, alpha: alpha)
    wire_bytes = (640, 0, 640, 40)
    # Each source has half the 1,024-bit HBM3 device at 5.6 Gb/s per bit.
    source_rate = 512 * 5.6e9 / 8
    expected = max(*(size / row["bandwidth_bytes_per_s"] for size, row in zip(wire_bytes, rows)),
                   1024 / source_rate)
    expected_pj = 8 * sum(size * row["energy_pj_per_bit"] for size, row in zip(wire_bytes, rows))
    assert seconds[link] == pytest.approx(expected, rel=1e-12, abs=0)
    assert energy[link] == pytest.approx(expected_pj * 1e-12, rel=1e-12, abs=0)
    assert all(row["lane_count"] > 0 for row in rows)
    controller = hw.meta["fabric"]["controller_routes"]["logic"]
    assert list(controller["source_supply_bytes_per_s"].values()) == [source_rate] * 2
    assert controller["intake_per_bank_bytes_per_s"] == 399.36e9
    assert all(row["requested_bytes_per_s"] == source_rate / 2 for row in rows)


def test_declared_bank_wire_cannot_exceed_intake():
    raw = hardware(two=False)
    raw["clock_domains"] = {"mode": "shared"}
    open_single_bank_edges(raw)
    raw["floorplan"]["routes"] = [{"host": "logic", "from": "phy/hbm/0/channel_group/0", "to": "array/0",
                                  "lanes": 12000}]
    hw = compile_fabric(raw)
    route, = placed_routes(hw, "controller")
    assert route["bandwidth_bytes_per_s"] == 585e9
    access = {"hbm": {"tensor": LevelTraffic(read_bytes=4096)}}
    seconds, _ = placed_link_service(hw, access, panel_payloads(hw, (((access, 1),),)))
    assert seconds["logic_controller_to_bank"] == pytest.approx(4096 / 399.36e9)
    raw["floorplan"]["routes"][0]["lanes"] = 10**500
    with pytest.raises(ValueError, match=r"floorplan.routes\[0\].lanes: give a finite positive number"):
        compile_fabric(raw)



def test_whole_die_cut_is_filled_after_small_port_and_honors_allocations():
    # 26 mm × 1/2 of M8 tracks / 0.0008 mm = 16,250 lanes.
    # 0.39 GHz × 1 bit/clock / 8 = 0.04875 GB/s per lane.
    rect = Rect(0, 0, 24, 26)
    wires = [Wire("logic", family, name, name, "bank", (0, y), (2, y), 0.39, demand, "M8")
             for family, name, y, demand in [("controller", "A", 1, 600e9), ("controller", "B", 13, 600e9),
                                            ("collective endpoint", "port", 25, 45e9)]]
    rows, limits, _ = size_wires({"logic": rect}, wires, {})
    assert [row["lane_count"] for row in rows] == [7663, 7663, 924]
    assert rows[2]["effective_bytes_per_s"] == 45e9
    cut = next(r for r in limits if r["limit"].startswith("horizontal cut"))
    assert cut["used"] == pytest.approx(cut["capacity"]) == 13
    assert all(row["bandwidth_bytes_per_s"] == pytest.approx(row["lane_count"] * 48.75e6) for row in rows)
    assert rows[0]["binding"] == cut["limit"]
    assert rows[2]["binding"] == "requested rate"
    key = ("logic", "A", "bank")
    fixed, _, _ = size_wires({"logic": rect}, wires, {key: ("hardware.floorplan.routes[0]", 8000, None, ())})
    assert [row["lane_count"] for row in fixed] == [8000, 7326, 924]
    with pytest.raises(ValueError, match=r"horizontal cut.*only 13 available"):
        size_wires({"logic": rect}, wires, {key: ("hardware.floorplan.routes[0]", 16250, None, ())})


def test_wired_detour_crosses_cut_twice_and_charges_its_length():
    rect = Rect(0, 0, 10, 2)
    wire = Wire("logic", "controller", "data", "phy", "array", (1, 0), (2, 1), .39, 45e9, "M8")
    key = ("logic", "phy", "array")
    rows, limits, _ = size_wires({"logic": rect}, [wire], {key: ("hardware.floorplan.routes[0]", None, None, ((3, 0),))})
    row, = rows
    assert row["length_mm"] == 4
    assert row["lane_count"] == 625
    assert row["track_area_mm2"] == pytest.approx(625 * 0.0008 * 4)
    assert row["binding"] == "horizontal cut at 2.5 mm"
    assert next(r["used"] for r in limits if r["limit"] == row["binding"]) == pytest.approx(1.0)


def test_collective_declared_bank_attachment():
    raw = hardware()
    raw["system"].update(packages=2, between={
        "attachment": "scaleup_board", "host": "logic", "lanes": 8, "lane_gbps": 45,
        "links_per_rank": 1, "topology": "ring",
    })
    blocks = raw["floorplan"]["dies"]["logic"]["blocks"]
    port = box(840 / 26 - 1, 20, 1, 2, side="east", source="Study depth.", attach_to="array/1")
    blocks["collective/between/0"] = port
    rows = placed_routes(compile_fabric(raw), "collective endpoint")
    row, = rows
    assert row["to"] == "array/1"
    assert row["effective_bytes_per_s"] == 45e9
    del port["attach_to"]
    assert {row["to"] for row in placed_routes(compile_fabric(raw), "collective endpoint")} == {"array/0", "array/1"}


def check_opposite_edges_and_workload_effect(capsys, *, full_scale):
    from noblewoods.design import evaluate_config

    good_path = EXAMPLES / "design" / "hbm_floorplan_decode.yaml"
    poor_path = EXAMPLES / "design" / "hbm_poor_floorplan_decode.yaml"
    good = evaluate_config(good_path if full_scale else compact_decode(good_path))
    poor = evaluate_config(poor_path if full_scale else compact_decode(poor_path))
    plan = good["hardware"]["floorplan"]
    routes = [r for r in plan["routes"] if r["family"] == "controller"]
    assert len(routes) == 2 * 16 * 8
    for offset, x in ((0, 1.35), (1, 840 / 26 - 1.35)):
        group = [r for r in routes if r["from"].startswith(f"phy/hbm/{offset}/") and r["to"] == "array/0"]
        assert [r["from_mm"][0] for r in group] == pytest.approx([x] * 16)
        assert [r["from_mm"][1] for r in group] == pytest.approx([7.325 + i / 2 for i in range(16)])
        assert sorted(r["pseudochannel_slots"] for r in group) == [
            (offset * 32 + i, offset * 32 + i + 2) for i in range(0, 32, 2)]
    for arm, rate, pins in (
        (good, 45e9, [(11, 11.075), (51.30769230769231, 11.075)]),
        (poor, 36.27e9, [(13, 7), (13, 15)]),
    ):
        stacks = arm["hardware"]["floorplan"]["package"]["ranks"][0]["devices"]
        for index, pin in enumerate(pins):
            stack = stacks[f"hbm/{index}"]
            assert (stack["width_mm"], stack["height_mm"]) == (10.975, 10.975)
            assert stack["pins"]["external"] == pytest.approx(pin)
        assert arm["hardware"]["networks"]["between"]["delivery_bandwidth"]["effective_bytes_per_s"] == rate
    assert good["results"]["tokens_per_s"] > poor["results"]["tokens_per_s"]
    assert good["results"]["j_per_token"] < poor["results"]["j_per_token"]
    from noblewoods.cli import _print_design_result

    _print_design_result(good)
    console = capsys.readouterr().out
    assert console.index("tokens/s (output tokens)") < console.index("Floorplan placement-distance estimate")
    assert "256" in console and "GB/s" in console and "edge access" in console
    assert "phy/hbm/0/channel_group/0" not in console


def test_opposite_edges_and_workload_effect(capsys):
    check_opposite_edges_and_workload_effect(capsys, full_scale=False)
