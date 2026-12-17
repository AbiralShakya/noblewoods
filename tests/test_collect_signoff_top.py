"""Hierarchically signed-off mesh tops: every check must pass, on bound inputs, before a row is written."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "collect_signoff_top", Path(__file__).resolve().parents[1] / "physical/openroad/gemmini/collect_signoff_top.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

HEADER = "analysis\tboundary\tnegative_endpoints\tcovered_endpoints\twns_ns\n"
COUNTS = {"external_input": 6, "reset_to_child": 2, "external_output": 4, "external_to_register": 5,
          "register_to_external": 3, "register_to_register": 7, "register_to_child": 8, "child_to_register": 9}
SEAM_ENDPOINTS = 10
CAPTURE = 6 + 5 + 7 + 8 + 9 + SEAM_ENDPOINTS
OUTPUT = 4 + 3


def _scopes(**changes):
    rows = {(a, n): (0, c, "0.050") for a in ("setup", "hold") for n, c in COUNTS.items()}
    rows[("setup", "external_input")] = (0, 6, "0.012")
    rows[("hold", "reset_to_child")] = (0, 2, "0.004")
    for key, value in changes.items():
        analysis, name = key.split("__")
        if value is None:
            rows.pop((analysis, name))
        else:
            rows[(analysis, name)] = value
    return HEADER + "".join(f"{a}\t{n}\t{k}\t{c}\t{w}\n" for (a, n), (k, c, w) in rows.items())


SEAM = ("analysis\tnegative_endpoints\tcovered_endpoints\tdynamic_endpoints\tconstant_nets\twns_ns\n"
        f"setup\t0\t{SEAM_ENDPOINTS}\t{SEAM_ENDPOINTS}\t3\t0.615\n"
        f"hold\t0\t{SEAM_ENDPOINTS}\t{SEAM_ENDPOINTS}\t3\t0.244\n")
CONSTANTS = "net\tdriver\treceiver\tvalue\n" + "".join(f"n{i}\tu_left/so{i}\tu_right/si{i}\t0\n" for i in range(3))
ROW = "     | {:>20} | {:>6} | {:>12} | {:>8} | {:>10} |\n"


def _coverage(*rows):
    head = ("     |      Check Type      | No. of |     Met      | Violated |  Untested  |\n"
            "     |                      | Checks |              |          |            |\n"
            "     |----------------------+--------+--------------+----------+------------|\n")
    return head + "".join(ROW.format(name, met + bad + skip, f"{met} (99%)", f"{bad} (0%)", f"{skip} (1%)")
                          for name, met, bad, skip in rows)


LATE = _coverage(("ExternalDelay (Late)", OUTPUT, 0, 0), ("PulseWidth", 40, 0, 0), ("Setup", CAPTURE, 0, 2))
EARLY = _coverage(("ExternalDelay (Early)", OUTPUT, 0, 0), ("PulseWidth", 40, 0, 0), ("Hold", CAPTURE, 0, 0))
UNTESTED = "Setup u_left/tie0/D tied to a constant\nSetup u_left/tie1/D tied to a constant\n"
DRC_SUMMARY = """=== CALIBRE::DRC-H SUMMARY REPORT
Layout Path(s):            layout.gds
Layout Primary Cell:       {top}
--- RULECHECK RESULTS STATISTICS
RULECHECK Metal1.1 .......... TOTAL Result Count = {m1} (0)
RULECHECK Antenna.metal1 .... TOTAL Result Count = 0 (0)
--- SUMMARY
TOTAL DRC RuleChecks Executed:   2
TOTAL DRC Results Generated:     {m1} (0)
"""
LVS_REPORT = """LAYOUT NAME:              mask.lvs.rep.sp ('{top}')
SOURCE NAME:              /run/devices.cdl ('{top}')

                               OVERALL COMPARISON RESULTS

                         #       ###################       _   _
                   #   #         #     CORRECT     #         |
                         #       ###################

  CORRECT        PE                            PE
  {block}        MeshBlock                     MeshBlock
  CORRECT        Mesh                          Mesh
"""
SDC = ("create_clock [get_ports {clock}]  -name core_clock -period 3.600000 -waveform {0.000000 1.800000}\n"
       "set_input_delay -add_delay 0.72 -clock [get_clocks {core_clock}] [get_ports {io_in_a_0_0_bits[0]}]\n")


LATENCY = ("set_clock_latency -source -early -max -rise -5.3986 [get_ports {clock}] -clock core_clock\n"
           "set_clock_latency -source -late -max -fall -5.02999 [get_ports {clock}] -clock core_clock\n")


def _sources(tmp_path, stages=2, latency=0, rows=16, columns=16):
    pe = tmp_path / "pe.v"
    pe.write_text(f"module MulAddRecFNPipe_l{stages}_e8_s24 (\n);\nendmodule\n"
                  f"module PE (\n);\n\tMulAddRecFNPipe_l{stages}_e8_s24 result_mac (\n\t);\nendmodule\n")
    tiles = 4
    block = "".join(f"\tTile tile_{i} (\n\t);\n" for i in range(tiles))
    block += "".join(f"\treg [15:0] r_{i}_0_bits;\n" for i in range(tiles * (latency + 1)))
    ports = "".join(f"\tio_in_a_{r}_0_bits,\n" for r in range(rows)) + "".join(
        f"\tio_in_b_{c}_0_bits,\n" for c in range(columns))
    inputs = "\tinput clock;\n\tinput reset;\n" + "".join(f"\tinput [1:0] io_in_a_{r}_0_bits;\n" for r in range(rows))
    mesh = tmp_path / "mesh.v"
    mesh.write_text(f"module Tile (\n);\nendmodule\nmodule MeshBlock (\n{block});\nendmodule\n"
                    f"module Mesh (\n{ports});\n{inputs}\tMeshBlock block_0 (\n\t);\nendmodule\n")
    return pe, mesh


def _inputs(rows=16):
    return ["clock", "reset"] + [f"io_in_a_{r}_0_bits[{b}]" for r in range(rows) for b in range(2)]


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _record(tmp_path, *, boundary=None, baseline=None, seam=SEAM, coverage=(LATE, EARLY), untested=UNTESTED,
            die=(4000.0, 3000.0), m1=0, top="Mesh", block="CORRECT", sdc=SDC, ideal=None, finite=None,
            finite_sdc=None, power=None, extra_lib=False, manifest_edit=None):
    pe, mesh = _sources(tmp_path)
    db, sta, run = tmp_path / "db", tmp_path / "sta", tmp_path / "run"
    for d in (db / "libs", db / "mmmc", sta, run):
        d.mkdir(parents=True, exist_ok=True)
    libs = [db / "libs" / "Cells_typical.lib", db / "libs" / "Child_typ.lib"]
    for lib in libs:
        lib.write_text(f"library ({lib.stem}) {{}}\n")
    layout, source = run / "Mesh.gds.gz", run / "Mesh.physical.v"
    layout.write_bytes(b"layout")
    source.write_text("module Mesh ();\nendmodule\n")
    child_layout, child_lef = run / "Child.gds.gz", db / "libs" / "Child.lef"
    child_source = run / "Child.physical.v"
    child_source.write_text("module Child ();\nendmodule\n")
    child_layout.write_bytes(b"child layout")
    child_lef.write_text("MACRO Child\nEND Child\n")
    spef = sta / "Mesh.spef.gz"
    spef.write_bytes(b"parasitics")
    loaded = libs + ([db / "libs" / "Stale_typ.lib"] if extra_lib else [])
    files = {
        "sdc": (db / "mmmc" / "mode.sdc", sdc),
        "latency_sdc": (db / "mmmc" / "latency.sdc", LATENCY),
        "floorplan": (db / "Mesh.fp", f"Head Box: 0.0000 0.0000 {die[0]:.4f} {die[1]:.4f}\n"
                                      f"Core Box: 1.1400 1.1200 {die[0] - 1.14:.4f} {die[1] - 1.12:.4f}\n"),
        "analysis_views": (sta / "analysis-views.rpt", "     |   |    + timing: " + "\n          ".join(
            str(p) for p in loaded) + "\n"),
        "boundary": (sta / "boundary-summary.tsv", boundary or _scopes()),
        "seam": (sta / "seam-summary.tsv", seam),
        "seam_constants": (sta / "seam-constants.tsv", CONSTANTS),
        "baseline": (tmp_path / "baseline.tsv", baseline or _scopes()),
        "ideal_inputs": (tmp_path / "ideal.txt", "".join(f"{p}\n" for p in (ideal if ideal is not None
                                                                              else _inputs()))),
        "drc": (run / "Mesh.drc.summary", DRC_SUMMARY.format(top=top, m1=m1)),
        "lvs": (run / "mask.lvs.rep", LVS_REPORT.format(top=top, block=block)),
    }
    if untested is not None:
        files["untested"] = (tmp_path / "untested.txt", untested)
    if finite is not None:
        files["finite_drive"] = (tmp_path / "finite.tsv", finite)
        files["finite_drive_sdc"] = (tmp_path / "finite.sdc", finite_sdc)
    for path, text in files.values():
        path.write_text(text)
    cover = []
    for k, text in enumerate(coverage):
        cover.append(sta / f"coverage-{k}.rpt")
        cover[-1].write_text(text)
    if power is not None:
        files["power"] = (tmp_path / "power.json", None)
        (tmp_path / "power.json").write_text(json.dumps(power(libs, layout, spef, source)))
    entries = {role: [path] for role, (path, _) in files.items()}
    entries.update({"coverage": cover, "pe_source": [pe], "mesh_source": [mesh], "layout": [layout],
                    "lvs_source": [source, child_source], "liberty": libs, "child_layout": [child_layout], "lef": [child_lef],
                    "parasitics": [spef]})
    written = [str(p) for p in cover] + [str(files[r][0]) for r in ("untested", "ideal_inputs") if r in files]
    manifest = {"database": str(db), "problems": [],
                "pinned": {"Child_typ.lib": _digest(libs[1]), "Child.lef": _digest(child_lef),
                           "Child.gds.gz": _digest(child_layout), "Child.physical.v": _digest(child_source)},
                "files": {r: [{"path": str(p), "sha256": _digest(p)} for p in ps] for r, ps in entries.items()},
                "jobs": {"stream": {"database": str(db), "layout": str(layout), "child_layouts": [str(child_layout)]},
                         "coverage": [{"source": str(sta), "reports": written}],
                         "drc": {"layout": str(layout), "report": str(files["drc"][0])},
                         "lvs": {"layout": str(layout), "sources": [str(source), str(child_source)],
                                 "report": str(files["lvs"][0])},
                         "timing": {"database": str(db), "run": str(sta), "reports": [str(files[r][0]) for r in (
                             "analysis_views", "boundary", "seam", "seam_constants")]}}}
    if finite is not None:
        manifest["jobs"]["finite_drive"] = {"source": str(sta), "reports": [
            str(files["finite_drive"][0]), str(files["finite_drive_sdc"][0])]}
    if manifest_edit:
        manifest_edit(manifest)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    argv = ["--format", "bf16", "--manifest", str(tmp_path / "manifest.json"), "--pe-source", str(pe),
            "--mesh-source", str(mesh)] + [a for c in cover for a in ("--coverage", str(c))]
    for role, (path, _) in files.items():
        argv += [f"--{role.replace('_', '-')}", str(path)]
    return module.parser().parse_args(argv)


def test_passing_record_reads_geometry_period_and_hierarchy_from_bound_sources(tmp_path):
    row = module.collect(_record(tmp_path))
    assert row["mesh"] == [16, 16] and row["mac_pipeline_stages"] == 2 and row["tile_latency"] == 0
    assert row["hierarchy"] == ["PE", "MeshBlock", "Mesh"]
    assert row["routed"]["period_ps"] == pytest.approx(3600)
    assert row["routed"]["setup_slack_ns"] == pytest.approx(0.012)
    assert row["routed"]["hold_slack_ns"] == pytest.approx(0.004)
    assert row["routed"]["core_area_mm2"] == pytest.approx((4000 - 2.28) * (3000 - 2.24) / 1e6)
    assert row["block"] == [8, 8] and "relative_error" not in row
    comparison = row["composed_comparison"]
    assert set(comparison) == {"core_area_mm2", "period_ps"}
    assert all(c["use"] == "descriptive only" and c["reason"] for c in comparison.values())
    assert comparison["period_ps"]["routed"] == pytest.approx(3600)
    assert row["timing_coverage"]["untested_reasons"] == {"Setup: tied to a constant": 2}
    assert row["timing_coverage"]["checks"]["PulseWidth"]["checks"] == 40
    assert row["drc"] == {"rule_checks": 2, "antenna_checks": 1, "results": 0}
    assert row["timing_liberty"] == ["Cells_typical.lib", "Child_typ.lib"]
    assert row["structure"] == "die" and row["fits_reticle_field"] and row["seam_constant_nets"] == 3
    assert row["input_drive"]["ideal_input_bits"] == 34 and row["input_drive"]["ideal_clock_ports"] == ["clock"]
    assert row["input_drive"]["closure"].startswith("33 data and reset input bits are timed with ideal sources")
    assert row["pinned_child_views"] == ["Child.gds.gz", "Child.lef", "Child.physical.v", "Child_typ.lib"]
    assert "active_power_w" not in row["routed"] and row["power_scope"].startswith("Not measured")
    assert set(row["views_sha256"]) == {"Mesh.gds.gz", "Mesh.physical.v", "Cells_typical.lib", "Child_typ.lib",
                                        "Mesh.spef.gz", "Child.lef", "Child.gds.gz", "Child.physical.v"}


@pytest.mark.parametrize("changes, message", [
    ({"setup__external_input": (2, 6, "-0.131")}, "external_input: 2 negative"),
    ({"hold__register_to_child": (0, 8, "-0.013")}, "register_to_child: 0 negative endpoints, WNS -0.013"),
    ({"setup__external_input": (0, 6, "nan")}, "not finite"),
    ({"hold__external_input": (0, 5, "0.3")}, "setup and hold cover different endpoint counts"),
    ({"hold__reset_to_child": None}, "setup and hold cover different scopes"),
    ({"setup__made_up": (0, 1, "0.1"), "hold__made_up": (0, 1, "0.1")}, "unknown scope"),
    ({"setup__reset_to_child": (0, 7, "0.1"), "hold__reset_to_child": (0, 7, "0.1")}, "must be part of"),
])
def test_boundary_timing_gaps_are_refused(tmp_path, changes, message):
    table = _scopes(**changes)
    with pytest.raises(ValueError, match=message):
        module.collect(_record(tmp_path, boundary=table, baseline=table))


def test_omitted_scopes_and_seam_gaps_are_refused(tmp_path):
    with pytest.raises(ValueError, match="differ from the baseline"):
        module.collect(_record(tmp_path, boundary=_scopes(setup__child_to_register=None,
                                                          hold__child_to_register=None)))
    with pytest.raises(ValueError, match="duplicate scope"):
        module.collect(_record(tmp_path, boundary=_scopes() + "setup\texternal_input\t0\t6\t0.5\n"))
    with pytest.raises(ValueError, match="one setup and one hold"):
        module.collect(_record(tmp_path, seam="\n".join(SEAM.splitlines()[:2]) + "\n"))
    with pytest.raises(ValueError, match="10 covered of 12 dynamic"):
        module.collect(_record(tmp_path, seam=SEAM.replace("\t10\t10\t3\t0.615", "\t10\t12\t3\t0.615")))
    with pytest.raises(ValueError, match="3 constant seam nets listed, summary says"):
        module.collect(_record(tmp_path, seam=SEAM.replace("\t3\t", "\t4\t")))


@pytest.mark.parametrize("change, message", [
    ({"coverage": (LATE,)}, "0 tested Hold checks"),
    ({"coverage": (LATE, EARLY.replace("40 (99%)", "39 (99%)").replace("|     40 |", "|     39 |"))},
     "PulseWidth counts do not add up or disagree"),
    ({"coverage": (_coverage(("ExternalDelay (Late)", OUTPUT, 0, 0), ("Setup", CAPTURE - 2, 2, 2)), EARLY)},
     "violated checks"),
    ({"coverage": (_coverage(("ExternalDelay (Late)", OUTPUT, 0, 0), ("Setup", CAPTURE - 1, 0, 3)), EARLY)},
     "tested Setup checks, the setup scopes cover"),
    ({"untested": UNTESTED.splitlines()[0] + "\n"}, "2 untested Setup checks, 1 itemized"),
    ({"untested": UNTESTED.replace("Setup", "Hold")}, "untested Setup checks, 0 itemized"),
    ({"untested": UNTESTED.replace("tie1", "tie0")}, "duplicate Setup u_left/tie0/D"),
    ({"untested": "Setup u_left/tie0/D\nSetup u_left/tie1/D tied\n"}, "needs a check type, a pin and a reason"),
    ({"m1": 3}, "3 DRC results"),
    ({"top": "Other"}, "DRC ran on Other top cell"),
    ({"block": "INCORRECT"}, "not compared CORRECT"),
    ({"sdc": SDC.replace("{clock}", "{other}")}, "one clock with a positive period on port clock"),
    ({"extra_lib": True}, "unrecorded Liberty"),
])
def test_coverage_constraint_drc_and_lvs_gaps_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        module.collect(_record(tmp_path, **change))


def test_drc_without_antenna_rules_is_refused(tmp_path):
    args = _record(tmp_path)
    args.drc.write_text(args.drc.read_text().replace("Antenna.metal1", "Metal2.1"))
    with pytest.raises(ValueError, match="does not match any recorded drc file"):
        module.collect(args)
    with pytest.raises(ValueError, match="no antenna rule checks"):
        module.calibre_drc(args.drc, "Mesh")


@pytest.mark.parametrize("edit, message", [
    (lambda m: m["jobs"]["drc"].update(report=m["jobs"]["lvs"]["report"]), "not the one its job wrote"),
    (lambda m: m["jobs"]["lvs"].update(layout="/elsewhere/Mesh.gds"), "one recorded layout"),
    (lambda m: m["jobs"]["lvs"].update(sources=["/elsewhere/Mesh.physical.v"]), "recorded source netlists"),
    (lambda m: m["pinned"].pop("Child.physical.v"), "lvs_source views are not pinned"),
    (lambda m: m["jobs"]["timing"].update(database="/elsewhere/db"), "different database"),
    (lambda m: m["jobs"]["stream"].update(database="/elsewhere/db"), "different database"),
    (lambda m: m["jobs"]["stream"].update(layout="/elsewhere/Mesh.gds.gz"), "one recorded layout"),
    (lambda m: m["jobs"]["stream"].update(child_layouts=[]), "child layouts other than"),
    (lambda m: m["pinned"].update({"Child.lef": "e" * 64}), "differ from their pinned digests"),
    (lambda m: m["pinned"].update({"Other.lib": "e" * 64}), "missing or differ"),
    (lambda m: m.update(pinned={}), "lacks pinned child views or merged child layouts"),
    (lambda m: (m["jobs"]["stream"].update(child_layouts=[]), m["files"].pop("child_layout")),
     "lacks \\['child_layout'\\]"),
    (lambda m: m["files"].pop("lef"), "lacks \\['lef'\\]"),
    (lambda m: m["files"].pop("parasitics"), "lacks \\['parasitics'\\]"),
    (lambda m: m["pinned"].pop("Child.gds.gz"), "child_layout views are not pinned"),
    (lambda m: (m["pinned"].pop("Child.lef"), m["pinned"].pop("Child_typ.lib")), "lef views are not pinned"),
    (lambda m: m["jobs"]["coverage"][0].update(source="/elsewhere/sta"), "not the recorded timing run"),
    (lambda m: m["jobs"]["coverage"][0]["reports"].pop(), "ideal_inputs was not written by a recorded coverage"),
    (lambda m: m["problems"].append("a job copied another run"), "staging found a job copied another run"),
    (lambda m: m["jobs"]["timing"].update(reports=m["jobs"]["timing"]["reports"][1:]), "analysis_views report"),
    (lambda m: m["files"]["sdc"][0].update(sha256="0" * 64), "does not match any recorded sdc"),
    (lambda m: m["files"]["coverage"].pop(), "manifest lists 1 coverage files, 2 given"),
    (lambda m: (m.update(database=m["database"] + "/libs"), m["jobs"]["timing"].update(database=m["database"]),
                m["jobs"]["stream"].update(database=m["database"])), "sdc is not from the implementation database"),
])
def test_inputs_must_be_the_recorded_job_files(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        module.collect(_record(tmp_path, manifest_edit=edit))


def test_die_beyond_one_reticle_is_only_a_labeled_test_structure(tmp_path):
    args = _record(tmp_path, die=(109311.75, 2070.6))
    with pytest.raises(ValueError, match="exceeds the .* reticle field"):
        module.collect(args)
    args.test_structure = True
    row = module.collect(args)
    assert not row["fits_reticle_field"]
    assert row["structure"].startswith("circuit characterization test structure: not a manufacturable single die")


def test_ideal_inputs_must_be_exactly_the_undriven_elaborated_bits(tmp_path):
    with pytest.raises(ValueError, match="lists 0 ports; the constraints leave 34"):
        module.collect(_record(tmp_path, ideal=[]))
    with pytest.raises(ValueError, match="lists 33 ports"):
        module.collect(_record(tmp_path, ideal=_inputs()[1:]))
    row = module.collect(_record(tmp_path, sdc=SDC + "set_driving_cell -lib_cell BUF_X1 [all_inputs -no_clocks]\n",
                                 ideal=["clock"]))
    assert row["input_drive"] == {"ideal_input_bits": 1, "ideal_clock_ports": ["clock"], "input_delay_ns": [0.72],
                                  "closure": "Every data and reset input is timed with its driver."}


DRIVEN_SCOPES = {n: COUNTS[n] for n in ("external_input", "external_to_register", "reset_to_child")}
EDGES = [("-rise", "-min"), ("-fall", "-min"), ("-rise", "-max"), ("-fall", "-max")]


def _written(drivers, latency=LATENCY, sdc=SDC):
    """Constraints as the timing tool writes them: header, mode commands, view latency, then drivers."""
    return ("#  Generated by: timing tool\n" + "\n".join("  ".join(line.split(" ", 1)) for line in sdc.splitlines())
            + "\n" + latency + drivers)


ALL_EDGES = "".join(f"set_driving_cell -lib_cell BUF_X32 {t} {m} [get_ports {{{p}}}]\n"
                    for p in ["reset"] + [f"io_in_a_{r}_0_bits[{b}]" for r in range(16) for b in range(2)]
                    for t, m in EDGES)
FINITE_SDC = _written(ALL_EDGES)


def _finite(changes=None):
    rows = {(a, n): (0, c, "0.020") for a in ("setup", "hold") for n, c in DRIVEN_SCOPES.items()}
    rows.update(changes or {})
    return HEADER + "".join(f"{a}\t{n}\t{k}\t{c}\t{w}\n" for (a, n), (k, c, w) in rows.items())


def test_finite_drive_retiming_closes_ideal_inputs_only_when_complete(tmp_path):
    row = module.collect(_record(tmp_path, finite=_finite(), finite_sdc=FINITE_SDC))
    closure = row["input_drive"]["closure"]
    assert "33 data and reset input bits are ideal in the main analysis and re-timed with set_driving_cell " \
           "-lib_cell BUF_X32 on external_input, external_to_register, reset_to_child, with non-negative slack on " \
           "those paths" in closure
    assert row["input_drive"]["finite_drivers"] == ["set_driving_cell -lib_cell BUF_X32"]
    assert row["input_drive"]["input_delay_ns"] == [0.72]
    assert "clock keeps an ideal source at the start of the propagated tree" in closure
    missing = HEADER + "".join(f"{line}\n" for line in _finite().splitlines()[1:]
                               if "external_to_register" not in line)
    with pytest.raises(ValueError, match="misses \\['external_to_register'\\]"):
        module.collect(_record(tmp_path, finite=missing, finite_sdc=FINITE_SDC))
    with pytest.raises(ValueError, match="finite-drive timing fails"):
        module.collect(_record(tmp_path, finite=_finite({("setup", "reset_to_child"): (2, 2, "-0.041")}),
                               finite_sdc=FINITE_SDC))


def test_drive_scenarios_are_reported_as_measured_without_implying_a_pass(tmp_path):
    weak = _finite({("setup", "reset_to_child"): (2, 2, "-0.061"), ("setup", "external_input"): (2, 6, "-0.061")})
    args = _record(tmp_path, finite=_finite(), finite_sdc=FINITE_SDC)
    files = []
    for name, text in (("drv_BUF_X32", _finite()), ("drv_BUF_X8", weak)):
        files.append(tmp_path / f"finite-drive-{name}.tsv")
        files[-1].write_text(text)
    manifest = json.loads(args.manifest.read_text())
    manifest["files"]["drive_scenario"] = [{"path": str(f), "sha256": _digest(f)} for f in files]
    manifest["jobs"]["finite_drive"]["reports"] += [str(f) for f in files]
    args.manifest.write_text(json.dumps(manifest))
    args.drive_scenario = files
    drive = module.collect(args)["input_drive"]
    assert drive["scenarios"]["drv_BUF_X32"]["passes"] is True
    assert drive["scenarios"]["drv_BUF_X8"] == {"kind": "driving cell", "setup_wns_ns": -0.061, "hold_wns_ns": 0.02,
                                                 "scopes": ["external_input", "external_to_register", "reset_to_child"],
                                                 "passes": False}
    assert "only where marked" in drive["scenarios_scope"]
    manifest["jobs"]["finite_drive"]["reports"].pop()
    args.manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="drive_scenario was not written by a recorded finite-drive job"):
        module.collect(args)


@pytest.mark.parametrize("finite_sdc, message", [
    (_written(""), "33 ideal inputs still undriven"),
    (_written(ALL_EDGES.replace(" -fall -max [get_ports {reset}]", " -fall -min [get_ports {reset}]")),
     "1 inputs are driven on only some edges"),
    (_written(ALL_EDGES, latency=LATENCY.replace("-5.3986", "-5.0")), "not the routed mode and view constraints"),
    (_written(ALL_EDGES, latency=""), "not the routed mode and view constraints"),
    (_written(ALL_EDGES, latency=LATENCY + LATENCY.splitlines()[0] + "\n"), "not the routed mode and view"),
    (_written(ALL_EDGES, latency="".join(reversed(LATENCY.splitlines(True)))), "not the routed mode and view"),
    (_written(ALL_EDGES, sdc="\n".join(reversed(SDC.splitlines())) + "\n"), "not the routed mode and view"),
    (_written("set_drive 0 [all_inputs]\n"), "zero drive resistance is an ideal source"),
    (_written("set_drive -rise 0.0 [all_inputs]\n"), "zero drive resistance is an ideal source"),
    (_written("set_driving_cell -lib_cell BUF_X32 [get_ports io_in_a_*]\n"), "ambiguous driver target"),
    (_written("set_driving_cell -lib_cell BUF_X32 [remove_from_collection [all_inputs] [get_ports reset]]\n"),
     "ambiguous driver target"),
    (_written("set_driving_cell -lib_cell BUF_X32 [get_ports {no_such_port}]\n"), "not an input port"),
    (_written("set_driving_cell [all_inputs -no_clocks]\n"), "needs a library cell"),
    (FINITE_SDC + "set_input_transition 0.2 [all_inputs]\n", "not the routed mode and view constraints"),
    (FINITE_SDC.replace("0.72", "0.50"), "not the routed mode and view constraints"),
    (_written("set_driving_cell -lib_cell BUF_X32 [get_ports {reset}]\n"), "32 ideal inputs still undriven"),
])
def test_finite_drive_constraints_must_only_add_real_drivers(tmp_path, finite_sdc, message):
    with pytest.raises(ValueError, match=message):
        module.collect(_record(tmp_path, finite=_finite(), finite_sdc=finite_sdc))


def test_finite_drive_must_come_from_a_job_of_the_timing_run(tmp_path):
    def elsewhere(m):
        m["jobs"]["finite_drive"]["source"] = "/elsewhere/sta"
    with pytest.raises(ValueError, match="finite_drive job copied /elsewhere/sta"):
        module.collect(_record(tmp_path, finite=_finite(), finite_sdc=FINITE_SDC, manifest_edit=elsewhere))

    def unwritten(m):
        m["jobs"]["finite_drive"]["reports"].pop()
    with pytest.raises(ValueError, match="finite_drive_sdc was not written by a recorded finite-drive job"):
        module.collect(_record(tmp_path, finite=_finite(), finite_sdc=FINITE_SDC, manifest_edit=unwritten))


def test_elaborated_mac_stages_and_tile_latency_select_the_block(tmp_path):
    pe, mesh = _sources(tmp_path, stages=1, latency=1)
    found = module.elaborated_geometry("bf16", pe, mesh)
    assert (found["mac_pipeline_stages"], found["tile_latency"], found["tiles_per_block"]) == (1, 1, 4)
    assert (found["pe_module"], found["block_module"], found["top_module"]) == ("PE", "MeshBlock", "Mesh")
    assert len(found["input_bits"]) == 34


def _power(total=1.6, core=1.5, ports=0.1, annotated=10, period=3600, input_ports="driven",
           limitations=("zero-delay activity, no glitch power", "no IR drop"), views=None, inputs=None, **window):
    def make(libs, layout, spef, source):
        named = {p.name: _digest(p) for p in [*libs, layout]}
        read = {"Mesh.spef.gz": _digest(spef), "Mesh.physical.v": _digest(source), "PE_typ.lib": "f" * 64}
        return {"views_sha256": views(named) if views else named, "inputs_sha256": inputs(read) if inputs else read,
                "activity": {"annotated_nets": annotated, "total_nets": 10}, "input_ports": input_ports,
                "limitations": list(limitations),
                "real": [{"period_ps": period, "mismatches": 0, "outputs_checked": 64,
                          "pe_replay": {"samples": 4096, "mismatches": 0},
                          "power_w": {"total": {"total_w": total}, "core": {"total_w": core},
                                      "input_port_nets_w": ports}, **window}]}
    return make


def test_power_keeps_core_and_input_port_nets_and_is_whole_design_only_when_complete(tmp_path):
    row = module.collect(_record(tmp_path, power=_power()))
    assert row["routed"]["active_power_w"] == pytest.approx(1.6)
    assert row["routed"]["core_power_w"] == pytest.approx(1.5)
    assert row["routed"]["input_port_nets_w"] == pytest.approx(0.1)
    assert row["composed_comparison"]["core_power_w"]["use"] == "descriptive only"
    assert row["activity"]["limitations"] == ["zero-delay activity, no glitch power", "no IR drop"]
    assert "no IR drop" in row["power_scope"] and row["power_inputs_sha256"]["PE_typ.lib"] == "f" * 64
    row = module.collect(_record(tmp_path, power=_power(annotated=7)))
    assert "active_power_w" not in row["routed"] and row["routed"]["partial_power_w"] == pytest.approx(1.6)
    assert "3 of 10 nets not annotated" in row["power_scope"] and "core_power_w" not in row["composed_comparison"]
    row = module.collect(_record(tmp_path, power=_power(total=1.5, ports=0.0, input_ports="ideal")))
    assert "ideal sources" in row["power_scope"] and "active_power_w" not in row["routed"]


@pytest.mark.parametrize("power, message", [
    (_power(period=3136), "not at the 3600 ps"),
    (_power(mismatches=1), "clean captured-operand"),
    (_power(pe_replay={"samples": 4096, "mismatches": 2}), "PE replay"),
    (_power(total=float("nan")), "not a finite positive power"),
    (_power(core=0.0), "not a finite positive power"),
    (_power(ports=-0.1), "not a finite non-negative power"),
    (_power(total=1.7), "is not core 1.5 W \\+ input-port nets 0.1 W"),
    (_power(input_ports="ideal"), "ideal input ports cannot carry"),
    (_power(annotated=0), "positive count"),
    (_power(input_ports="unknown"), "input_ports must say"),
    (_power(limitations=()), "modeled limitations"),
    (_power(limitations=("",)), "modeled limitations"),
    (_power(views=lambda v: {**v, "Child_typ.lib": "d" * 64}), "not exactly the checked views"),
    (_power(views=lambda v: {k: d for k, d in v.items() if k != "Mesh.gds.gz"}), "not exactly the checked views"),
    (_power(views=lambda v: {**v, "Mesh.spef.gz": "d" * 64}), "not exactly the checked views"),
    (_power(inputs=lambda r: {**r, "Mesh.spef.gz": "d" * 64}), "differ from the recorded signoff files"),
    (_power(inputs=lambda r: {k: d for k, d in r.items() if k != "Mesh.spef.gz"}), "recorded top parasitics"),
    (_power(inputs=lambda r: {**r, "Mesh.physical.v": "d" * 64}), "differ from the recorded signoff files"),
])
def test_unclean_or_unbound_power_is_refused(tmp_path, power, message):
    with pytest.raises(ValueError, match=message):
        module.collect(_record(tmp_path, power=power))


def test_packaged_hierarchical_record_is_a_labeled_test_structure_that_passed_signoff():
    rows = json.loads((Path(__file__).resolve().parents[1] / "data/openroad/nangate45_gemmini_macro_route_bf16.json")
                      .read_text())
    row = next(r for r in rows if r.get("implementation") == "hierarchical")
    assert (row["format"], row["mesh"], row["mac_pipeline_stages"], row["tile_latency"]) == ("bf16", [64, 64], 2, 0)
    assert not row["fits_reticle_field"] and row["structure"].startswith("circuit characterization test structure")
    assert min(row["routed"]["setup_slack_ns"], row["routed"]["hold_slack_ns"]) >= 0
    assert row["routed"]["period_ps"] == 3600 and row["routed"]["active_power_w"] > row["routed"]["core_power_w"] > 0
    assert row["drc"]["results"] == 0 and row["lvs"]["cells_correct"][0] == "PE"
    assert all(c["violated"] == 0 for c in row["timing_coverage"]["checks"].values())
    assert "finite_drive" in row["input_drive"] and row["power_scope"].startswith("Whole mesh")
    assert row["activity"]["annotated_nets"] == row["activity"]["total_nets"]
    assert row["composed_comparison"]["core_power_w"]["use"] == "descriptive only"
    assert row["input_drive"]["finite_drivers"] == ["set_driving_cell -lib_cell BUF_X32"]
    assert row["input_drive"]["input_delay_ns"] == [0.72]
    scenarios = row["input_drive"]["scenarios"]
    assert scenarios["drv_BUF_X32"]["passes"] and not scenarios["drv_BUF_X8"]["passes"]
    assert scenarios["drv_BUF_X8"]["setup_wns_ns"] < 0
    assert scenarios["ideal"]["kind"] == "ideal reference" and "ideal-source reference" in row["input_drive"]["scenarios_scope"]
    assert all(v["setup_wns_ns"] >= 0 and v["hold_wns_ns"] >= 0 for v in scenarios.values() if v["passes"])
    assert "relative_error" not in row
    assert all(c["use"] == "descriptive only" and c["reason"] for c in row["composed_comparison"].values())
