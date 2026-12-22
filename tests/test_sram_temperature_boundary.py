import json
import math
import re
from hashlib import sha256
from types import SimpleNamespace

import pytest

from vlsr.backends import hotspot, openram
from vlsr.cli import main
from vlsr.ir import Access, Op, Tensor, Workload
from vlsr.run import save_workload
from vlsr.thermal import PackageThermal
from vlsr.thermal_characterization import sram_organization
from sram_routed_evidence import (
    executed_programs, idle_controls, install_witnesses, listing, reuse_validated_routed_records, routed_macro,
    routed_pulses,
)


@pytest.mark.parametrize("temperature, outside", [
    (math.nextafter(0.0, -math.inf), True), (0, False), (25, False),
    (50, False), (math.nextafter(50.0, math.inf), True),
])
def test_sram_qualification_bounds_are_inclusive(temperature, outside):
    # The limit follows the selected record and applies to every installed block.
    # Its upper and lower bounds can be breached by different banks.
    placement = SimpleNamespace(targets={"memory:working_set": {0: {"bank0": 1}, 1: {"bank1": 1}}})
    tables = {"memory:working_set": {
        "rows": [{"temperature_c": t} for t in (0, 25, 50)], "source": "Fixture", "sha256": "a" * 64}}
    failures = PackageThermal.sram_temperature_failures(
        placement, tables, ({"bank0": 25, "bank1": temperature},))
    assert bool(failures) is outside
    if outside:
        failure, = failures
        assert failure["component"] == "memory:working_set"
        assert failure["qualified_range_c"] == [0, 50]
        assert failure["temperature_range_c"] == sorted([25, temperature])
        assert failure["failed_corners"] == []


@pytest.fixture
def design(tmp_path):
    organization = sram_organization()
    macro = openram.macro(**organization)
    # The temporary curve exercises range handling with the compiled macro's nominal scale.
    temperatures = (0, 25, 50)
    failed = [{"temperature_c": t, "reason": "Write-zero state was not retained in this fixture."}
              for t in (75, 100, 125)]
    record = {
        **organization, "process": "TT", "vdd": openram.load_table(organization["tech"])["conditions"]["vdd"],
        "source": "Synthetic qualification fixture",
        "points": [
            {"temperature_c": t, "leakage_w": macro["leakage_w"] * scale,
             "min_period_ns": macro["min_period_ns"], "read_delay_ns": macro["clk_to_dout_ns"],
             "read_pj": macro["read_energy_pj"], "write_pj": macro["write_energy_pj"]}
            for t, scale in zip(temperatures, (0.5, 1, 2), strict=True)],
        "failed_corners": failed,
    }
    (tmp_path / "macro.json").write_text(json.dumps(record))
    side = 64
    lhs, rhs, out = (Tensor(name, "activation", side ** 2 * 2, "bf16") for name in ("lhs", "rhs", "out"))
    kernel = Op("multiply", "matmul", "prefill", 2 * side ** 3, "bf16",
                (Access(lhs, read_bytes=lhs.bytes), Access(rhs, read_bytes=rhs.bytes),
                 Access(out, write_bytes=out.bytes)), m=side, n=side, k=side)
    save_workload(Workload("dense", "prefill", 1, side, side, [kernel]), tmp_path / "call.json")
    return {
        "hardware": {"extends": "fabric_direct_dram",
                     "thermal": {"model": "hotspot", "policy": "reject", "tj_max_c": {"*": 100},
                                 "characterization": {"memory:sram": {"file": "macro.json"}}},
                     # The preset leaves DRAM and endpoint standby uncharacterized. Hold
                     # them fixed so the package heat ledger reaches the SRAM boundary.
                     "asserted": {
                         f"{path}.{field}": {"value": value, "source": "Synthetic standby for the SRAM boundary fixture.",
                                             "scope": path}
                         for path, field, value in (
                             ("links.dram_attachment", "leakage_w_per_lane", 1e-4),
                             ("links.fabric_between", "leakage_w_per_lane", 1e-4),
                             ("memory.dram", "leakage_w", 0.1))}},
        "workload": {"model": "call.json", "precision": dict.fromkeys(
            ("weights", "activations", "kv_cache", "compute"), "bf16")},
        "options": {"estimate_range": False},
    }, failed


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
@pytest.mark.parametrize("ambient, policy, serving", [(30, "reject", False), (51, "throttle", False),
                                                     (51, "ignore", True)])
def test_design_reports_sram_boundary_from_hotspot(design, ambient, policy, serving,
                                                  compact_package_mesh, tmp_path, capsys):
    config, failed = design
    config["hardware"]["thermal"].update(ambient_c=ambient, policy=policy)
    if serving:
        record_path = tmp_path / "macro.json"
        record = json.loads(record_path.read_text())
        record["points"].append({**record["points"][-1], "temperature_c": 60,
                                 "leakage_w": 2 * record["points"][-1]["leakage_w"]})
        record["macro_config_sha256"] = None
        record_path.write_text(json.dumps(record))
        config = {"pools": {"installed": {"hardware": config["hardware"]}},
                  "stages": [{"name": "prompt", "pool": "installed",
                              "workload": {**config["workload"], "phase": "prefill"}}],
                  "schedule": {"policy": "sequential", "slo": {"ttft_s": 1}},
                  "options": {**config["options"], "estimate_range": {"terms": []}}}
    path, output = tmp_path / "design.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))
    assert main(["design", str(path), "--detail", "--json-out", str(output)]) == 0
    captured = capsys.readouterr()
    console = captured.out + captured.err
    result = json.loads(output.read_text())
    constraints = result["stages"][0]["constraints"] if serving else result["constraints"]
    metrics, thermal = result["results"], constraints["thermal"]
    assert thermal["model"] == "hotspot"
    assert thermal["grid_evaluations"] > 0
    assert thermal["mesh"]["history"]
    assert thermal["clock_search"]["tested_factors"] == [1.0]
    if ambient < 50:
        assert thermal["status"] == "within modeled junction limit"
        assert metrics["feasible"] is True and metrics["tokens_per_s"] > 0
        assert "UNQUALIFIED SRAM temperature" not in console
        assert "sram_temperature_failures" not in metrics
        return
    assert thermal["status"] == "unqualified SRAM temperature"
    assert metrics["operating_point_qualification"] == "unqualified"
    assert metrics["metrics_scope"] == "unqualified SRAM temperature"
    assert metrics["feasible"] is None
    assert constraints["infeasibility_reasons"] == []
    assert metrics["tokens_per_s"] is metrics["tokens_per_j"] is None
    assert metrics.get("nominal_tokens_per_s") is None
    assert result["latency"]["ttft_s"] is result["latency"]["slo_tokens_per_s"] is None
    assert result["cost_proxy"] is None
    assert thermal["component_characterization"]["memory:sram"]["status"] == "outside characterization"
    failures = metrics["sram_temperature_failures"]
    assert failures
    for failure in failures:
        assert failure["component"] == "memory:sram"
        assert failure["qualified_range_c"] == [0, 50]
        assert failure["temperature_range_c"][1] > 50
        assert failure["failed_corners"] == failed
        assert failure["reason"] in console
    assert "UNQUALIFIED SRAM temperature" in console
    assert "Throughput unverified" in console
    assert not re.search(r"\d\s+tokens/s\s+\(", console)
    assert "INFEASIBLE" not in console
    for corner in failed:
        assert f"failed qualification at {corner['temperature_c']} °C. {corner['reason']}" in console
    if serving:
        assert all("requires the routed macro manifest" in row["reason"] for row in failures)
        assert result["schedule"]["throughput_interval_s"] is None
        assert result["schedule"]["throughput_interval_s_per_batch"] is None
        for name in ("optimistic", "realistic"):
            point = result["estimate_range"][name]
            projection = point["nominal_projection"]
            assert point["sram_temperature_failures"] == projection["sram_temperature_failures"] == failures
            assert projection["status"] == "unavailable"
            assert all(value is None for value in projection["metrics"].values())
            assert failures[0]["reason"] in projection["missing_bounds"]["thermal.memory:sram.qualification"]


def extraction_fixture(top, cells):
    instances = "\n".join(f"xcell{index} bl_cell br_cell vdd gnd cell_1rw" for index in range(cells))
    deck = f""".subckt cell_1rw bl br vdd gnd
m1 bl q_bar q gnd nmos
m2 br q q_bar gnd nmos
.ends
.subckt sense_amp bl br dout en vdd gnd
m1 dout en gnd gnd nmos
m2 bl en dout gnd nmos
m3 br en dout gnd nmos
.ends
.subckt {top} dout0[0] vdd gnd
{instances}
m1 bl vdd gnd gnd nmos
m2 br vdd gnd gnd nmos
m3 sense vdd gnd gnd nmos
xsa bl br dout0[0] sense_rx vdd gnd sense_amp
rbl bl bl_cell 16
rbr br br_cell 17
rsense sense sense_rx 18
cbl bl_cell gnd 2f
cbr br_cell gnd 2f
csense sense_rx gnd 2f
cpair bl_cell br_cell 1f
csample sense_rx bl_cell 1f
.ends
"""
    probes = {"bl": "xsram.bl", "br": "xsram.br", "sense": "xsram.sense", "dout": "dout0[0]",
              "q": "xsram.xcell0.q", "qbar": "xsram.xcell0.q_bar"}
    return deck, probes


def test_extracted_sram_requires_live_resistance_and_coupling():
    from vlsr.backends.sram_extraction import verify_active_paths

    top = "macro"
    deck, probes = extraction_fixture(top, 1)
    assert verify_active_paths(deck, top, probes, 1) == {
        "sense": "xsram.sense_rx", "bl": "xsram.bl", "br": "xsram.br",
    }
    with pytest.raises(ValueError, match="interconnect resistance between live terminals on bl"):
        verify_active_paths(deck.replace("xsa bl br", "xsa bl_cell br"), top, probes, 1)
    with pytest.raises(ValueError, match="grounded and live inter-net coupling capacitance on br"):
        verify_active_paths(deck.replace("cpair bl_cell br_cell 1f", "cpair dangling br_cell 1f"), top, probes, 1)
    with pytest.raises(ValueError, match="cannot trace the addressed bitline pair"):
        verify_active_paths(deck.replace("xsa bl br", "xsa isolated br"), top, probes, 1)
    with pytest.raises(ValueError, match="bitline inputs are shorted"):
        verify_active_paths(deck.replace("xsa bl br", "xsa bl bl"), top, probes, 1)
    with pytest.raises(ValueError, match="positive finite SPICE resistance"):
        verify_active_paths(deck.replace("rbr br br_cell 17", "rbr br br_cell 0"), top, probes, 1)


@pytest.mark.skipif(not hotspot.available(), reason="HotSpot not installed")
def test_native_sram_runtime_uses_measured_layout_service_and_temperature_gap(
        design, compact_package_mesh, tmp_path, capsys, monkeypatch):
    from vlsr import design as design_module, packaging_compare
    from vlsr.backends.sram_extraction import (
        NGSPICE_LAUNCHER_SHA256, NGSPICE_LIBRARIES_SHA256, NGSPICE_SHA256, NGSPICE_STARTUP_SHA256, NOMINAL_MODELS_SHA256,
        extraction_identity, validate_access,
    )
    from vlsr.run import load_hw

    config, _ = design
    validated = reuse_validated_routed_records(monkeypatch)
    path = tmp_path / "macro.json"
    record = json.loads(path.read_text())
    # The routed macro carries its compiler schematic, extracted deck and accepted simulator bindings.
    macro = routed_macro("test_native_sram", 64 * 512)
    extracted = macro["deck"]
    extracted_sha = sha256(extracted.encode()).hexdigest()
    (tmp_path / "macro-extracted.sp").write_text(extracted)
    (tmp_path / "macro.sp").write_text(macro["schematic"])
    fingerprints = {kind: char * 64 for kind, char in zip(("config", "spice", "gds", "lef"), "abcd")}
    fingerprints["spice"] = sha256(macro["schematic"].encode()).hexdigest()
    probes = macro["probes"]
    record.update(macro_top="test_native_sram", rc_active_probes=probes, sense_receiver=macro["receiver_nodes"]["sense"],
                  macro_config_sha256=fingerprints["config"], delay_chain_stages=15,
                  receiver_nodes=macro["receiver_nodes"], idle_receivers=macro["idle_receivers"],
                  pulse_receivers=macro["pulse_receivers"],
                  netlist_sha256=extracted_sha, qualification_sha256="e" * 64, idle_driver_sha256="f" * 64,
                  physical_macro={"top": "test_native_sram", "artifacts_sha256": fingerprints,
                                  "geometry": {"width_um": 250, "height_um": 210, "area_um2": 52500}})
    record.update(models_sha256=NOMINAL_MODELS_SHA256, simulator_libraries_sha256=NGSPICE_LIBRARIES_SHA256,
                  simulator_startup_sha256=NGSPICE_STARTUP_SHA256,
                  simulator_files_sha256=[NGSPICE_LAUNCHER_SHA256, NGSPICE_SHA256],
                  versions={"openram": "1.2.48"}, max_relative_idle_delta=0.01,
                  settling_window_ns=[44, 46], idle_window_ns=[46, 48])
    reference_idle = record["points"][1]["leakage_w"]
    period_ns = 2.2
    evidence = tmp_path / "sram_evidence"
    evidence.mkdir()

    def artifact(text):
        data = text.encode()
        checksum = sha256(data).hexdigest()
        (evidence / f"{checksum}.txt").write_bytes(data)
        return checksum

    def samples(temperature, idle, read):
        liberty = (f'nom_temperature : {temperature}; timing_type : "minimum_period"; values("{period_ns}");\n'
                   'pin(dout0[0]){cell_rise(CELL_TABLE){values("0.8");}cell_fall(CELL_TABLE){values("0.8");}}\n')
        row = {"temperature_c": temperature, "min_period_ns": period_ns, "stimulus_period_ns": period_ns,
               "read_delay_ns": 0.8, "qualified_read_delay_ns": 1.1, "leakage_w": idle,
               "netlist_sha256": extracted_sha, "liberty_sha256": artifact(liberty), "generated_config_sha256": "2" * 64,
               "stimulus_sha256": "3" * 64, "idle_stimulus_sha256": "4" * 64}
        raw = {"delay_lh0": 0.8e-9, "delay_hl0": 0.8e-9, "slew_lh0": 0.1e-9, "slew_hl0": 0.1e-9,
               "delay_sen_receiver_one0": 0.4e-9, "delay_sen_receiver_zero0": 0.4e-9}
        vdd = record["vdd"]
        for bit, data, edge in ((1, "one", "lh"), (0, "zero", "hl")):
            raw.update({f"v_delay_{edge}0": bit * vdd, f"v_preclock_{edge}0": (1 - bit) * vdd,
                        f"v_dout_read_end_{data}0": bit * vdd, f"v_dout_sense_{data}0": (1 - bit) * vdd})
            for side, value in (("bl", bit * vdd), ("br", (1 - bit) * vdd)):
                raw[f"v_{side}_read_{data}0"] = value
                raw[f"v_{side}_sense_{data}0"] = value
                raw[f"v_{side}_receiver_{data}0"] = value
            for op in ("read", "write"):
                raw[f"v_q_a0_b0_{op}_{data}0"] = bit * vdd
                raw[f"v_qbar_a0_b0_{op}_{data}0"] = (1 - bit) * vdd
        for op, energy in (("read", read), ("write", 2 * read)):
            row[f"{op}_pj"] = energy
            power = idle + energy / (period_ns * 1e3)
            row[f"{op}_power_w_by_value"] = dict.fromkeys(("0", "1"), power)
            raw.update({f"{op}0_power0": power, f"{op}1_power0": power})
        raw.update(routed_pulses(vdd))
        _, measured = validate_access({"meas_raw": raw, "stimulus_period_ns": period_ns},
                                      temperature, vdd, extracted=True)
        controls, control_readings = idle_controls(record["idle_receivers"], vdd)
        current = -idle / vdd
        row.update(measured, idle_control_levels_v=controls, settling_check_w=-current * vdd)
        # Keep the exact rail-derived value even when dividing and multiplying by the model supply.
        row["leakage_w"] = -current * vdd
        readings = {"access": raw, "idle": {**control_readings, "i_idle": current, "i_settle": current}}
        listings = {key: artifact(listing(temperature, values)) for key, values in readings.items()}
        # The executed search, access and idle programs, their solver namespaces and startup files.
        row["executed_programs"], row["stimulus_sha256"], row["idle_stimulus_sha256"] = executed_programs(
            artifact, macro, record, temperature, listings["access"], listings["idle"])
        for key, stim in (("access", "stimulus_sha256"), ("idle", "idle_stimulus_sha256")):
            row[f"measured_{key}"] = {"netlist_sha256": extracted_sha, "stimulus_sha256": row[stim],
                                      "listing_sha256": listings[key], "sense_receiver": record["sense_receiver"],
                                      "raw": readings[key], "returncode": 0, "klu": True}
        return row

    def failed(temperature):
        evidence = {"temperature_c": temperature, "reason": "Test write-zero receiving edge failed.",
                    "netlist_sha256": extracted_sha, "manifest_sha256": record["extraction"]["manifest_sha256"],
                    "status": "unqualified", "stage_receipts": dict.fromkeys(("search", "access", "idle"), "5" * 64)}
        return {**{key: evidence[key] for key in ("temperature_c", "reason", "netlist_sha256")},
                "evidence_sha256": artifact(json.dumps(evidence))}

    corners = (0, 25, 50, 75, 100, 105)
    record["points"] = [samples(t, reference_idle * (i + 1), 8 + i) for i, t in enumerate(corners)]
    physical = record["physical_macro"]
    manifest_path = tmp_path / "routed.json"
    manifest = {
        "top": physical["top"], "geometry": physical["geometry"], "openram": "1.2.48",
        "settings": {"word_size": 64, "num_words": 512, "tech_name": "freepdk45", "num_banks": 1,
                     "num_rw_ports": 1, "num_r_ports": 0, "num_w_ports": 0, "route_supplies": True,
                     "perimeter_pins": True, "netlist_only": False, "trim_netlist": False,
                     "output_name": physical["top"], "delay_chain_stages": 15},
        "artifacts": {kind: {"sha256": digest} for kind, digest in fingerprints.items()},
    }
    manifest["artifacts"]["spice"]["file"] = "macro.sp"
    inputs = {"gds": fingerprints["gds"], "schematic": fingerprints["spice"]}
    magic = {"engine": "Magic", "version": "8.3.715", "executable_sha256": "6" * 64}
    tech_bytes = b"fixture tech"
    dep_bytes = b"fixture dependency"
    (tmp_path / "process.tech").write_bytes(tech_bytes)
    (tmp_path / "magic").write_bytes(dep_bytes)
    tech = {"file": "process.tech", "sha256": sha256(tech_bytes).hexdigest(), "source": "https://example.com/process",
            "revision": "fixture", "license": "Apache-2.0"}
    artifacts = {"spice": {"file": "macro-extracted.sp", "sha256": extracted_sha}}
    recipe = b"extract all"
    (tmp_path / "extract.tcl").write_bytes(recipe)
    artifacts["recipe"] = {"file": "extract.tcl", "sha256": sha256(recipe).hexdigest()}
    reports = {
        "drc": {"layout_sha256": inputs["gds"], "violations": 0},
        "lvs": {"inputs_sha256": {**inputs, "spice": extracted_sha}, "unmatched_devices": 0,
                "unmatched_nets": 0, "matched_devices": 65542, "matched_nets": 65545},
        "log": {"tool": magic, "technology_sha256": {tech["file"]: tech["sha256"]},
                "recipe_sha256": artifacts["recipe"]["sha256"], "layout_sha256": inputs["gds"],
                "layout_scope": "complete", "technology_scope": "qualified", "unresolved_cuts": 0,
                "spice_sha256": extracted_sha, "coupling_capacitance": True, "distributed_resistance": True,
                "element_counts": macro["counts"]},
    }
    for name, report in reports.items():
        filename = f"{name}.json"
        payload = json.dumps(report).encode()
        (tmp_path / filename).write_bytes(payload)
        artifacts[name] = {"file": filename, "sha256": sha256(payload).hexdigest()}
    manifest["extraction"] = {
        **magic, "technology": [tech], "dependencies": [{**tech, "file": "magic", "sha256": sha256(dep_bytes).hexdigest()}],
        "inputs_sha256": inputs, "artifacts": artifacts,
        "verification": {"drc": {"status": "pass", "gds": fingerprints["gds"]},
                         "lvs": {"status": "pass", **inputs, "spice": extracted_sha}},
    }
    install_witnesses(tmp_path, macro, manifest, fingerprints["spice"])
    manifest_path.write_text(json.dumps(manifest))
    record["extraction"] = extraction_identity(manifest, sha256(manifest_path.read_bytes()).hexdigest())
    record["failed_corners"] = [failed(125)]
    hardware = {**config["hardware"], "thermal": {**config["hardware"]["thermal"], "ambient_c": 55}}
    hardware["thermal"]["characterization"]["memory:sram"]["macro_manifest"] = manifest_path.name
    config["hardware"] = hardware
    declaration, output = tmp_path / "design.json", tmp_path / "result.json"

    def install_record():
        payload = json.dumps(record).encode()
        path.write_bytes(payload)
        hardware["thermal"]["characterization"]["memory:sram"]["file_sha256"] = sha256(payload).hexdigest()
        declaration.write_text(json.dumps(config))

    install_record()

    def inspect_hardware():
        return load_hw({**hardware, "thermal": {**hardware["thermal"], "characterization": {
            "memory:sram": {**hardware["thermal"]["characterization"]["memory:sram"], "file": str(path),
                            "macro_manifest": str(manifest_path)}}}})

    manifest["artifacts"]["gds"]["sha256"] = "9" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="macro_manifest: routed macro organization, layout or artifact identity differs"):
        inspect_hardware()
    manifest["artifacts"]["gds"]["sha256"] = fingerprints["gds"]
    manifest["openram"] = "1.2.47"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="macro_manifest: routed macro organization, layout or artifact identity differs"):
        inspect_hardware()
    manifest["openram"] = "1.2.48"
    manifest_path.write_text(json.dumps(manifest))
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="accepted SHA-256"):
        inspect_hardware()
    extraction = record.pop("extraction")
    install_record()
    with pytest.raises(ValueError, match="require routed RC extraction evidence"):
        inspect_hardware()
    record["extraction"] = extraction
    install_record()
    hw = inspect_hardware()
    assert validated  # the accepted bundle went through the production validator
    tier = next(level for level in hw.memory if level.name == "sram")
    installed = hw.meta["fabric"]["memory"]["sram"]["sram_macro"]
    assert tier.area_mm2 == pytest.approx(tier.capacity_bytes / 4096 * 0.0525)
    assert tier.leakage_w == pytest.approx(tier.capacity_bytes / 4096 * reference_idle * 2)
    assert installed["reference_c"] == 25
    assert installed["max_freq_ghz"] == pytest.approx(1 / period_ns)
    assert tier.controller_pipeline["clock_ghz"] == pytest.approx(1 / period_ns)

    assert main(["design", str(declaration), "--detail", "--json-out", str(output)]) == 0
    first = json.loads(output.read_text())
    console = capsys.readouterr().out
    thermal = first["constraints"]["thermal"]
    sampled = thermal["component_characterization"]["memory:sram"]
    assert first["results"]["feasible"] is True
    assert sampled["temperature_c"] > 50
    assert sampled["read_delay_ns"] == pytest.approx(1.1)
    assert sampled["physical_macro"]["artifacts_sha256"]["spice"] == fingerprints["spice"]
    assert "Failed qualification at 125 °C" in console

    service = {
        "pools": {"installed": {"hardware": hardware}},
        "stages": [{"name": "prompt", "pool": "installed", "workload": {**config["workload"], "phase": "prefill"}}],
        "schedule": {"policy": "sequential"},
        "options": config["options"],
    }
    declaration.write_text(json.dumps(service))
    assert main(["design", str(declaration), "--detail", "--json-out", str(output)]) == 0
    served = json.loads(output.read_text())
    captured = capsys.readouterr()
    stage, = served["stages"]
    installed_macro = served["hardware"]["pools"]["installed"]["fabric"]["memory"]["sram"]["sram_macro"]
    assert installed_macro["physical_macro"] == physical
    assert stage["constraints"]["thermal"]["component_characterization"]["memory:sram"]["temperature_c"] > 50
    assert stage["constraints"]["capacity_bytes"]["sram"]["total"] == tier.capacity_bytes
    assert served["results"]["feasible"] is True
    assert served["results"]["tokens_per_j"] > 0
    assert "Failed qualification at 125 °C" in captured.out + captured.err

    declaration.write_text(json.dumps(config))
    package_declaration = tmp_path / "package.json"
    package_declaration.write_text(json.dumps({
        **config, "workload": {**config["workload"], "batch": 1, "context": 64},
    }))
    package = packaging_compare.evaluate_point(package_declaration, "prefill", "shared", hotspot=True)
    assert package["feasible"] is True
    assert package["native_sram"]["sram"]["macro"]["physical_macro"] == physical
    assert package["native_sram"]["sram"]["macro"]["macro_manifest_sha256"] == installed["macro_manifest_sha256"]
    assert package["native_sram"]["sram"]["thermal"]["temperature_c"] > 50

    record["points"] = [samples(t, reference_idle * (i + 1), (8 + i) * (2 if t > 25 else 1))
                        for i, t in enumerate(corners)]
    install_record()
    assert main(["design", str(declaration), "--detail", "--json-out", str(output)]) == 0
    second = json.loads(output.read_text())
    capsys.readouterr()
    assert second["results"]["tokens_per_j"] < first["results"]["tokens_per_j"]

    record["points"] = [row for row in record["points"] if row["temperature_c"] != 50]
    record["failed_corners"].append(failed(50))
    install_record()
    assert main(["design", str(declaration), "--detail", "--json-out", str(output)]) == 0
    last = json.loads(output.read_text())
    captured = capsys.readouterr()
    metrics = last["results"]
    assert metrics["feasible"] is metrics["tokens_per_s"] is metrics["tokens_per_j"] is None
    failures = metrics["sram_temperature_failures"]
    assert failures and all(row["qualified_range_c"] == [0, 25] for row in failures)
    assert "failed qualification at 50 °C" in captured.out + captured.err

    hard_reason = "The board exceeds its electrical limit."
    metrics["feasible"] = False
    last["constraints"]["infeasibility_reasons"] = [hard_reason]
    monkeypatch.setattr(design_module, "evaluate_config", lambda *args, **kwargs: last)
    refused = packaging_compare.evaluate_point(package_declaration, "prefill", "shared", hotspot=True)
    assert refused["feasible"] is False and refused["infeasibility_reasons"] == [hard_reason]
    assert refused["sram_temperature_failures"] == failures
    assert hard_reason in refused["error"] and "failed qualification at 50 °C" in refused["error"]


def test_sampled_service_keeps_sram_and_electrical_failures():
    from vlsr.estimate_range import _simulation
    from vlsr.range_projection import unavailable_projection
    from vlsr.serving_simulation import UnverifiedProfile, check_profile_feasibility

    failure = {"component": "memory:sram", "reason": "The SRAM tier exceeds its qualified range.",
               "failed_corners": [{"temperature_c": 125, "reason": "Write receiving edge failed."}]}
    with pytest.raises(UnverifiedProfile) as caught:
        check_profile_feasibility("decode", False, ["Grid drop exceeds the declared limit."],
                                  {"sram_temperature_failures": [failure]})
    assert caught.value.status["feasibility_status"] == "infeasible"
    assert caught.value.status["infeasibility_reasons"] == ["decode: Grid drop exceeds the declared limit."]
    assert caught.value.status["sram_temperature_failures"] == [failure]
    sampled = _simulation({"simulation": caught.value.status})
    assert sampled["feasibility_status"] == "infeasible"
    assert sampled["infeasibility_reasons"] == caught.value.status["infeasibility_reasons"]
    assert sampled["unverified_reasons"] == caught.value.status["unverified_reasons"]
    projection = unavailable_projection({**sampled, "feasible": False, "omitted": {},
                                         "metrics": {"tokens_per_s": None}}, None)
    assert projection["infeasibility_reasons"] == sampled["infeasibility_reasons"]
    assert projection["sram_temperature_failures"] == [failure]


def test_sram_range_failure_allows_a_cooler_clock_trial():
    from vlsr.thermal import select_operating_point

    failure = {"qualified_range_c": [0, 105], "reason": "The full-power point exceeds the SRAM range."}

    def assess(schedule, clock):
        assert schedule == clock
        return {"status": "unqualified SRAM temperature" if clock > 0.5 else "within modeled junction limit",
                "sram_temperature_failures": [failure] if clock > 0.5 else [],
                "board_limit_exceeded": False, "ambient_c": 60}

    factor, _, result = select_operating_point(lambda factor: factor, assess, 1.0, floor=0.5, policy="throttle")
    assert factor == 0.5
    assert result["clock_search"]["trials"][0]["sram_temperature_failures"] == [failure]


def test_joint_decode_carries_sram_heat_bound_and_qualification(monkeypatch):
    from vlsr import serving_thermal

    name = "memory:working_set"
    failure = {"component": name, "qualified_range_c": [0, 105], "reason": "Joint heat exceeds the range."}
    table = {"physical_macro": {}, "rows": [
        {"temperature_c": 25, "read_pj": 1, "write_pj": 2},
        {"temperature_c": 105, "read_pj": 2, "write_pj": 6},
    ]}
    hw = SimpleNamespace(meta={"thermal_component_characterization": {name: table}},
                         package=SimpleNamespace(power_limit_w=None))
    report = SimpleNamespace(feasible=True, chips=1, thermal_policy="reject", metric_coverage={}, options={},
                             power_limit_w=None, seq_len=8, step_time_s=1.0,
                             thermal_detail={"component_service_feedback": {"used_temperature_c": {name: 25}}},
                             _scheduled_heat=lambda: (1.0, [(0.0, 1.0, {name: 2.0})], {}))

    def assess(power, *, bound_leakage):
        assert bound_leakage
        assert power[name] == pytest.approx(6.0)
        return {"status": "unqualified SRAM temperature", "sram_temperature_failures": [failure]}

    model = SimpleNamespace(hw=hw, assess=assess, declared_clock_power={})
    monkeypatch.setattr(serving_thermal, "PackageThermal", lambda *args, **kwargs: model)
    qualification = serving_thermal.qualify_growing_decode(SimpleNamespace(hardware=hw), [report], 1.0)
    assert qualification["peak_dynamic_w_per_active_rank"] == pytest.approx(6.0)
    assert qualification["sram_temperature_failures"] == [failure]
    boundary = serving_thermal.assumed_boundary("Joint decode.", (), sram_temperature_failures=[failure])
    assert boundary["status"] == "unqualified SRAM temperature"
