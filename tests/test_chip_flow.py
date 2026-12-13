"""Inputs the OpenROAD chip assembly writes for PDNSim: segmented macro power pins and explicit bump cases."""

import gzip
import importlib.util
import os
import subprocess
import json
from pathlib import Path

import pytest

CHIP = Path(__file__).resolve().parents[1] / "physical" / "openroad" / "chip"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, CHIP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_chip = _load("make_chip")
collect_chip = _load("collect_chip")


def test_power_pins_are_cut_at_the_metal7_strap_pitch():
    assert make_chip.strap_pitch_um() == pytest.approx(30.0)
    pieces = make_chip.pin_segments(1.0, 5799.0, 30.0)
    assert pieces[0][0] == 1.0 and pieces[-1][1] == 5799.0
    assert all(b - a <= 30.0 + 1e-9 for a, b in pieces)
    assert all(pieces[i][1] == pytest.approx(pieces[i + 1][0]) for i in range(len(pieces) - 1))
    assert make_chip.pin_segments(1.0, 5799.0, 0) == [(1.0, 5799.0)]


def test_lef_power_pin_rectangles_follow_the_segment_length():
    block = {"name": "b", "x": 0, "y": 0, "w": 100.0, "h": 301.0, "pins": [], "clock": False}
    whole = make_chip.lef({"b": block}, 0)
    cut = make_chip.lef({"b": block}, 30.0)
    vdd = lambda text: text.split("PIN VDD")[1].split("END VDD")[0].count(" RECT ")
    strips = vdd(whole)
    assert strips == 2                                 # x = 20 and 60 um, 2 um wide, inside 100 um
    assert vdd(cut) == strips * 10                     # 299 um of strip in ten 29.9 um pieces


def test_bump_cases_come_from_the_power_delivery_derivation():
    bumps = make_chip.bump_cases()
    row = next(r for r in json.loads(make_chip.PDN_JSON.read_text())["options"] if r["option"] == "microbump")
    reference = bumps["cases"][0]
    assert reference["case"] == "reference"
    assert reference["bump_dx_um"] == row["pad_spacing_um"] == reference["bump_dy_um"]
    assert reference["bump_size_um"] == row["pad_um"] < row["pitch_um"]
    assert reference["bump_interval"] == 1
    assert {c["case"] for c in bumps["cases"]} == {"reference", "pad_0.6x", "spacing_2x"}



def test_pin_cuts_snap_to_manufacturing_grid_and_keep_the_full_span():
    from decimal import Decimal

    pieces = make_chip.pin_segments(1, 5799, 30)
    assert pieces[:2] == [(1, 31), (31, 61)] and pieces[-1] == (5791, 5799)
    assert all(Decimal(str(v)) % make_chip.MANUFACTURING_GRID_UM == 0 for piece in pieces for v in piece)
    assert all(left[1] == right[0] for left, right in zip(pieces, pieces[1:]))
    for invalid in (-1, float("nan"), 0.001):
        with pytest.raises(ValueError, match="power_pin_segment_um"):
            make_chip.pin_segments(1, 5799, invalid)


def test_named_terminals_must_be_present_and_match_their_rectangle():
    geometry = {"width_mm": 1, "height_mm": 1, "x_mm": 0, "y_mm": 0}
    die = {"blocks": {"source": {**geometry, "x_mm": 0}, "array/0": {**geometry, "x_mm": 1},
                      "neighbor": {**geometry, "x_mm": 2}}}
    route = {"host": "d", "family": "bus", "lane_count": 1, "from": "source", "from_mm": [1, .5],
             "to": "array/0", "to_mm": [0, 0]}
    inspect = {"fabric": {"floorplan": {"dies": {"d": die}, "routes": [route]}, "logic": {}}}
    with pytest.raises(ValueError, match=r"routes\[0\].to: pin .* does not belong to placed block"):
        make_chip.build(inspect)
    route["to_mm"] = [2, .5]
    route.pop("to")
    with pytest.raises(ValueError, match="needs one named placed block"):
        make_chip.build(inspect)
    route.pop("to_mm")
    with pytest.raises(ValueError, match="expected finite from_mm, to_mm"):
        make_chip.build(inspect)
    with pytest.raises(ValueError, match="no selected compute die"):
        make_chip.build(inspect, "missing")
    die["blocks"].update({"a-b": geometry, "a/b": geometry})
    with pytest.raises(ValueError, match="colliding assembly name"):
        make_chip.build(inspect)


def test_openroad_invocation_wrapper_keeps_status_and_timing(tmp_path):
    times = tmp_path / "process.tsv"
    env = dict(os.environ, NW_OPENROAD_BIN="/bin/bash", NW_OPENROAD_TIMES=str(times), NW_OPENROAD_STEP="synth",
               STEP_NAME="2_1_floorplan")
    proc = subprocess.run([CHIP / "time_openroad.sh", "-c", "exit 23"], env=env)
    assert proc.returncode == 23
    name, elapsed, user, system, rss, status = times.read_text().strip().split("\t")
    assert name == "2_1_floorplan" and status == "23"
    assert all(float(v) >= 0 for v in (elapsed, user, system, rss))


def dump(directory, filename, data):
    (directory / filename).write_text(json.dumps(data))


def measurement_fixture(path, inputs, expected, blocks, segment, scale=1.0):
    """Synthetic tool evidence with independently specified measured values."""
    path.mkdir()
    dbu, die = expected["dbu"], expected["die"]
    mode = "ir" if segment == 0 else "full"
    names = collect_chip._raw_names(mode)
    checkpoints = {"2_floorplan.odb": ("a" if segment else "b") * 64}
    counts = make_chip.power_pin_counts(blocks, segment)
    inputs = {**inputs, "power_pin_segment_um": segment, "power_pin_rectangles": sum(v[0] for v in counts.values())}
    dump(path, "chip-inputs.json", inputs)
    log = []
    for i, case in enumerate(inputs["bumps"]["cases"]):
        tag = case["case"]
        dx, dy, size, interval = (case[k] for k in ("bump_dx_um", "bump_dy_um", "bump_size_um", "bump_interval"))
        log += [f"NW_IR_CASE {tag} bump_dx={dx} bump_dy={dy} bump_size={size} bump_interval={interval}",
                f"NW_CHECKPOINT 2_floorplan.odb {checkpoints['2_floorplan.odb']}",
                f"[INFO PSM-0073] Using bump pattern on metal7 with x-pitch {dx}um, y-pitch {dy}um, "
                f"and size {size}um with a reduction factor of {interval}x.",
                "Source nodes: 28000", "Net : VDD", "Total power : 1.88e+01 W", "Supply voltage : 1.10e+00 V",
                f"NW_IR_COMPLETE {tag}"]
        worst = (.0025 * scale if segment else 1.3) + i * .0005
        dump(path, f"ir-{tag}.metrics.json", {
            "design_powergrid__drop__worst__net:VDD__corner:typical": worst,
            "design_powergrid__drop__average__net:VDD__corner:typical": worst / 2,
        })
        (path / f"chip-openroad.json.{tag}.voltage.csv.gz").write_bytes(gzip.compress((
            "Instance,Terminal,Layer,X location,Y location,Voltage\n" + "".join(
                f"{pin.split('/')[0]},VDD,metal6,0,0,{1.1 - worst}\n" for pin in expected["clock_sinks"])).encode()))
    (path / "ir.log").write_text("\n".join(log) + "\n")
    db = [f"dbu {dbu}", "stdcells 0", "supply VDD metal6 metal7", "supply VSS metal6 metal7"]
    db += [kind + " " + " ".join(map(str, box)) for kind, box in
           (("die", die), ("core", expected["requested_core"]))]
    for key, rows in (("macro", expected["macro"]), ("signal", expected["signal"]), ("power_pin", counts)):
        db.extend(f"{key} {name} " + " ".join(map(str, v)) for name, v in rows.items())
    (path / "chip-openroad.json.floorplan.tsv").write_text("\n".join(db) + "\n")
    steps = collect_chip.FULL_STEPS if mode == "full" else collect_chip.IR_STEPS
    (path / "step-times.tsv").write_text("step\twall_seconds\texit_status\n" +
                                         "".join(f"{step}\t0.22\t0\n" for step in steps))
    processes = ["version", "2_1_floorplan", "2_2_floorplan_macro", "2_4_floorplan_pdn", *collect_chip.IR_STEPS[3:]]
    (path / "openroad.txt").write_text("test tool version\n")
    if mode == "full":
        checkpoints["5_1_grt.odb"] = "c" * 64
        processes.extend(("4_1_cts", "5_1_grt"))
        (path / "chip-openroad.json.routed.tsv").write_text(("\n".join(db) + "\n").replace("stdcells 0", "stdcells 1"))
        tile = round(expected["target_global_route_tile_um"] * dbu)
        grt = ["CUGR congestion report:", "Total - 348.00 48.00 13.00 61.00 17.53",
               f"NW_GCELL_TILE_DBU {tile}", "NW_GCELL_NATIVE_TILE_DBU 9000",
               f"NW_GCELL_X 0 {die[2] // tile} {tile}", f"NW_GCELL_Y 0 {die[3] // tile} {tile}",
               "NW_CLOCK_SOURCE clock 0 1000 280 1280", "NW_CLOCK_CELL clkbuf_0 BUF_X1",
               "NW_CLOCK_NET clock", "Wire capacitance: 4 pF"]
        for i, pin in enumerate(expected["clock_sinks"]):
            grt.extend((f"NW_CLOCK_PIN {pin} 20000 20000 20300 20300", f"NW_CLOCK_SINK {pin}",
                        f" (core_clock ^) r 1.000000000 : {2 + i / 10}"))
        grt.append(f"NW_CHECKPOINT 5_1_grt.odb {checkpoints['5_1_grt.odb']}")
        (path / "5_1_grt.log").write_text("\n".join(grt) + "\n")
        (path / "4_1_cts.log").write_text("CTS log fixture\n")
        (path / "chip-openroad.json.routes.tsv").write_text("clock 6000000\n" +
                                                            "".join(f"{n} 800000\n" for n in expected["signal"]))
        dump(path, "chip-openroad.json", {"clock_nets": 1, "clock_buffers": 1, "clock_buffer_area_um2": 9,
                                         "clock_wire_um": 3000,
                                         "routed_wire_um": (6000000 + 800000 * len(expected["signal"])) / dbu})
        dump(path, "chip-openroad.json.clock-power.json", [{"name": "clkbuf_0", "internal": .003, "switching": .002, "total": .005}])
    (path / "openroad-step-times.tsv").write_text("step\twall_seconds\tuser_seconds\tsystem_seconds"
                                                 "\tmax_rss_kib\texit_status\n" +
                                                 "".join(f"{step}\t0.22\t0.20\t0.02\t1234\t0\n" for step in processes))
    return {"schema": 1, "mode": mode, "inspect_sha256": inputs["inspect_sha256"], "openroad_sha256": "tool",
            "flow_inputs_sha256": {**dict.fromkeys(("chip.v", "blocks.lib", "blocks.tcl", "psm_sources.tcl",
                                                   "constraint.sdc"), "same"), "blocks.lef": str(segment)},
            "platform_sha256": {"platform": "version"}, "flow_scripts_sha256": {"flow": "version"},
            "checkpoints_sha256": checkpoints,
            "record_sha256": {name: collect_chip.digest(path / name) for name in names}}


def test_compare_requires_fresh_complete_matched_arms(tmp_path):
    compare = _load("compare_chip")
    root = CHIP.parents[2]
    fixture = root / "data/chip/hbm_floorplan_inspect.json.gz"
    decompressed = tmp_path / "inspect.json"
    decompressed.write_bytes(gzip.decompress(fixture.read_bytes()))
    f = json.loads(decompressed.read_bytes())
    _, die, blocks, nets, _, _, _ = make_chip.build(f)
    expected = make_chip.expected_database(die, blocks, nets)
    inputs = make_chip.write(decompressed, tmp_path / "generated")
    prediction = json.loads((root / "data/derivations/chip_grid.json").read_text())
    segmented, single = tmp_path / "segmented", tmp_path / "unsegmented"
    for path, segment in ((segmented, 30), (single, 0)):
        manifest = measurement_fixture(path, inputs, expected, blocks, segment)
        dump(path, "run-complete.json", manifest)
    out = compare.compare(segmented, single, prediction, fixture)
    pdn = compare.compare(segmented, single, prediction, fixture, pdn_only=True)
    assert len(pdn["rows"]) == 4 and pdn["ir_segmentation_pair"] == out["ir_segmentation_pair"]
    assert out["ir_segmentation_pair"]["reference"]["segmented_minus_unsegmented_mv"] == pytest.approx(-1297.5)
    rows = {r["quantity"]: r for r in out["rows"]}
    assert rows["die area"]["openroad"] == pytest.approx(841.09719155905)
    assert rows["signal wirelength"]["openroad"] == 1664
    assert rows["rising clock insertion delay"]["openroad"] == 2.7
    assert rows["rising clock skew"]["openroad"] == pytest.approx(.7)
    dump(segmented, "chip.json", {"power_grid": {"worst_ir_drop_mv": 99}})
    assert compare.compare(segmented, single, prediction, fixture)["rows"] == out["rows"]
    for path, checkpoint, mismatch in (
        (single, "2_floorplan.odb", "IR case reference"),
        (segmented, "5_1_grt.odb", "global route"),
    ):
        file = path / "run-complete.json"
        manifest = json.loads(file.read_text())
        checkpoints = manifest.pop("checkpoints_sha256")
        dump(path, file.name, manifest)
        with pytest.raises(ValueError, match="invalid checkpoint receipt"):
            compare.compare(segmented, single, prediction, fixture)
        manifest["checkpoints_sha256"] = {**checkpoints, checkpoint: "d" * 64}
        dump(path, file.name, manifest)
        with pytest.raises(ValueError, match=f"{mismatch} used a different checkpoint"):
            compare.compare(segmented, single, prediction, fixture)
        manifest["checkpoints_sha256"] = checkpoints
        dump(path, file.name, manifest)
    log = segmented / "ir.log"
    valid = log.read_text()
    log.write_text(valid.replace("NW_IR_COMPLETE spacing_2x", ""))
    with pytest.raises(ValueError, match="changed after the run"):
        compare.compare(segmented, single, prediction, fixture)
    manifest = json.loads((segmented / "run-complete.json").read_text())
    manifest["record_sha256"]["ir.log"] = collect_chip.digest(log)
    dump(segmented, "run-complete.json", manifest)
    with pytest.raises(ValueError, match="incomplete IR case spacing_2x"):
        compare.compare(segmented, single, prediction, fixture)
    log.write_text(valid.replace("size 15um", "size 25um"))
    manifest["record_sha256"]["ir.log"] = collect_chip.digest(log)
    dump(segmented, "run-complete.json", manifest)
    with pytest.raises(ValueError, match="unexpected applied PDNSim bump settings"):
        compare.compare(segmented, single, prediction, fixture)
    (segmented / "run-complete.json").unlink()
    with pytest.raises(FileNotFoundError, match="run-complete.json"):
        compare.compare(segmented, single, prediction, fixture)


def test_segment_ladder_extrapolates_to_the_strap_pitch_and_checks_the_anchor(tmp_path):
    compare = _load("compare_chip")
    root = CHIP.parents[2]
    fixture = root / "data/chip/hbm_floorplan_inspect.json.gz"
    decompressed = tmp_path / "inspect.json"
    decompressed.write_bytes(gzip.decompress(fixture.read_bytes()))
    _, die, blocks, nets, _, _, _ = make_chip.build(json.loads(decompressed.read_bytes()))
    expected = make_chip.expected_database(die, blocks, nets)
    inputs = make_chip.write(decompressed, tmp_path / "generated")
    prediction = json.loads((root / "data/derivations/chip_grid.json").read_text())
    assert prediction["power_pin_segment_um"] == 30
    runs = {}
    # Reference-case worst drops of 3, 4 and 6.5 mV at 60, 120 and 240 um, and 2.25 mV in the 30 um archive.
    for segment, scale in ((120, 1.6), (60, 1.2), (240, 2.6), (0, 1.0), (30, .9)):
        runs[segment] = tmp_path / f"s{segment}"
        manifest = measurement_fixture(runs[segment], inputs, expected, blocks, segment, scale)
        if segment != 30:
            dump(runs[segment], "run-complete.json", manifest)
    out = compare.compare(runs[120], runs[0], prediction, fixture, ladder=[runs[60], runs[240]], anchor=runs[30])
    worst = out["ir_discretization"]["cases"]["reference"]["worst_ir_drop_mv"]
    assert worst["basis"] == "first-order extrapolation"
    assert worst["value"] == pytest.approx(2.5)
    assert worst["spread_mv"] == pytest.approx(.375)
    assert worst["value_minus_anchor_mv"] == pytest.approx(.25)
    rows = {r["quantity"]: r for r in out["rows"]}
    assert rows["worst IR drop, VDD (reference)"]["openroad"] == pytest.approx(2.5)
    summary = compare.chip_summary(out)
    assert summary["ir_drop_vdd"]["reference"]["worst_mv"] == pytest.approx(2.5)
    assert summary["clock_tree"]["rising_skew_ns"] == pytest.approx(.7)
    assert set(summary["model_error"]) == {r["quantity"] for r in out["rows"]}
    assert summary["status"]["worst_ir_drop"] == "measured"
    assert summary["status"]["per_region_tiled_ir_solve"] == "not run tonight"
    with pytest.raises(ValueError, match="no value at the target"):
        compare.compare(runs[120], runs[0], prediction, fixture)
    with pytest.raises(ValueError, match="must be distinct"):
        compare.compare(runs[120], runs[0], prediction, fixture, ladder=[runs[120]])
    with pytest.raises(ValueError, match="target segment length"):
        compare.compare(runs[120], runs[0], prediction, fixture, ladder=[runs[60]], anchor=runs[240])
