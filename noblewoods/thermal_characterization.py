"""Connect temperature-characterization records to named physical components."""

from bisect import bisect_left
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import math
from operator import itemgetter
from pathlib import Path
import re

from noblewoods.thermal_leakage import TEMPERATURE_TOL_C, at_temperature

FIELD = "hardware.thermal.characterization"
MAX_SERVICE_TRIALS = 6
NOMINAL_CELL_RECORD = "nangate45_inverter_nominal.json"
TRUSTED_ROUTED_LOGIC_TABLES = "trusted_routed_logic_tables.json"


_ROLES = {"nangate45_inverter_nominal.json": "openroad.inverter_nominal",
          "nangate45_cell_internal_energy_temperature.json": "openroad.cell_internal_energy",
          "logic_temperature_leakage.json": "openroad.logic_temperature_leakage"}


def _openroad_data(name):
    """The active process pack's file for a cell record named here by its 45 nm file name."""
    from noblewoods._resources import resource_path
    from noblewoods.techpack import data_file

    return data_file(_ROLES[name]) if name in _ROLES else resource_path("data", "openroad", name)


def nominal_energy_qualification(record=None):
    """State whether the committed nominal cell record reproduces the shipped internal-energy tables."""
    record = record if record is not None else json.loads(_openroad_data(NOMINAL_CELL_RECORD).read_text())
    receipt = record["nominal_qualification"]
    energy = receipt["metrics"]["internal_energy"]
    window = re.search(r"(\d+(?:\.\d+)?)% output swing", record["measurement_boundary"]["internal_energy"])
    basis = f"{window.group(1)}% output-swing window" if window else "recorded window"
    cell = record.get("cell", "INV_X1")
    temperature = record["temperature_c"]
    if receipt["passed"] is not True or energy["violations"]:
        return (f"{cell} internal energy does not reproduce the reference library at {temperature:g} C "
                f"({energy['violations']} of {energy['samples']} points outside tolerance, {basis})")
    return (f"{cell} internal energy reproduces the reference library at {temperature:g} C "
            f"({energy['samples']} of {energy['samples']} points within tolerance, {basis})")


LOGIC_ENERGY_STATUS = ("not evaluated: no compute unit gives a routed internal and load energy split; "
                       f"{nominal_energy_qualification()}")


def trusted_routed_logic_digests(manifest=None):
    """SHA-256 digests of the reviewed routed logic tables whose committed bytes still match their entry.

    Each entry attests independently verified coverage of every linked cell's nominal Liberty arc and
    table coordinate, including applicable constraints. A table whose bytes differ from its entry is untrusted.
    """
    manifest = Path(manifest) if manifest is not None else _openroad_data(TRUSTED_ROUTED_LOGIC_TABLES)
    trusted = set()
    for entry in json.loads(manifest.read_text())["tables"]:
        path = manifest.parent / entry["file"]
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == entry["sha256"]:
            trusted.add(entry["sha256"])
    return frozenset(trusted)


TRUSTED_ROUTED_LOGIC_TABLE_DIGESTS = trusted_routed_logic_digests()
CELL_INTERNAL_ENERGY = "nangate45_cell_internal_energy_temperature.json"
# Assumption (not measured): the recorded sweep covers combinational cells only. Flip-flops and other
# unswept cells of a routed block are taken to follow the pointwise upper envelope of the swept cells'
# internal-energy ratios, which keeps the most internal energy at every temperature above the reference.
INTERNAL_ENERGY_ASSUMPTION = ("internal-energy ratio is the upper envelope of the swept INV_X1, INV_X4 and "
                              "NAND2_X1; flip-flops and other unswept cells are assumed to follow it, including the "
                              "clock-crossing FIFO registers, the CLKGATETST_X1 gating cell and the CLKBUF_X3 "
                              "clock buffer")
NOMINAL_ENERGY_BASIS = "nominal: no internal/load split"
MIXED_ENERGY_BASIS = "mixed: temperature-repriced and nominal energy"
SPLIT_ENERGY_BASIS = ("internal energy at block temperature; load switching C x VDD^2 at its routed value; "
                      + INTERNAL_ENERGY_ASSUMPTION)


def internal_energy_law(record=None):
    """Temperature ratio applied to a routed block's internal energy, and the cells it was measured on."""
    if record is None:
        curve, cells = _installed_internal_energy_law()
        return curve, list(cells)
    nominal = json.loads(_openroad_data(NOMINAL_CELL_RECORD).read_text())
    return _internal_energy_law(record, nominal)


def _installed_internal_energy_law(sweep=None):
    if sweep is None:
        sweep = _openroad_data(CELL_INTERNAL_ENERGY).read_text()
    return _validated_internal_energy_law(sweep, _openroad_data(NOMINAL_CELL_RECORD).read_text())


@lru_cache(maxsize=1)
def _validated_internal_energy_law(sweep, nominal):
    curve, cells = _internal_energy_law(json.loads(sweep), json.loads(nominal))
    return curve, tuple(cells)


def _internal_energy_law(record, nominal):
    where = f"data/openroad/{CELL_INTERNAL_ENERGY}"
    if nominal["reference_sha256"] not in {row["sha256"] for row in record["inputs"]}:
        raise ValueError(f"{where}: sweep does not compare against the reference library")
    cells = record["cells"]
    for cell, row in cells.items():
        if any(count != row["points_per_temperature"] for count in row["nominal_within_bound"].values()):
            raise ValueError(f"{where}: {cell} does not reproduce every reference internal-energy point at "
                             f"{record['reference_c']:g} C")
    axes = {tuple(point["temperature_c"] for point in row["rows"]) for row in cells.values()}
    if len(axes) != 1:
        raise ValueError(f"{where}: cells cover different temperatures")
    [axis] = axes
    curve = tuple((t, max(row["rows"][i]["internal_ratio"] for row in cells.values())) for i, t in enumerate(axis))
    return curve, sorted(cells)


def logic_energy_basis(power, split=()):
    """Energy basis of each dynamic heat component in a package power map.

    Components with a routed internal/load split (``split``) reprice their internal part at the solved
    block temperature, as do clock-domain handoffs and charged clock trees. Every other dynamic component
    (SRAM tiers without a declared record, NoC and die-to-die links, hand-declared and GPU units) keeps its
    declared nominal energy.
    """
    return {name: SPLIT_ENERGY_BASIS if name in split else NOMINAL_ENERGY_BASIS
            for name in sorted(power) if not str(name).startswith("static:")}


def energy_basis_lines(basis):
    grouped = {}
    for name, label in basis.items():
        grouped.setdefault(label, []).append(name)
    return [f"{label} ({', '.join(names)})" for label, names in sorted(grouped.items())]


def resolve_paths(thermal, root):
    declarations = thermal["characterization"]
    if not isinstance(declarations, dict) or not declarations:
        raise ValueError(f"{FIELD}: give a nonempty mapping keyed by compute:<unit> or memory:<tier>")
    resolved = {}
    for name, row in declarations.items():
        where = f"{FIELD}.{name}"
        allowed = ({"file", "macro_manifest", "file_sha256"} if str(name).startswith("memory:") else
                   {"file", "clock", "block", "netlist_sha256", "activity_sha256", "energy_field", "energy_keys"})
        if not isinstance(row, dict) or set(row) - allowed:
            raise ValueError(f"{where}: give a file and the implementation and activity fields for routed logic")
        file = row.get("file")
        if not isinstance(file, str) or not file.strip():
            raise ValueError(f"{where}.file: give a characterization file path")
        resolved[name] = {**row, "file": str((root / file).resolve())}
        if "macro_manifest" in row:
            manifest = row["macro_manifest"]
            if not isinstance(manifest, str) or not manifest.strip():
                raise ValueError(f"{where}.macro_manifest: give the routed SRAM manifest path")
            resolved[name]["macro_manifest"] = str((root / manifest).resolve())
    return {**thermal, "characterization": resolved}


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def read_table(path, where):
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, ValueError) as error:
        raise ValueError(f"{where}.file: cannot read {path.name}: {error}") from None
    if not isinstance(data, dict) or not isinstance(data.get("source"), str) or not data["source"].strip():
        raise ValueError(f"{where}.file: expected a characterization record with source provenance")
    return data, sha256(raw).hexdigest()


def nominal_logic_timing(table, reference_library, where):
    error = f"{where}.file: expected passing nominal Liberty qualification for every linked cell and timing arc at 25 C"
    receipt = table.get("qualification")
    if (not isinstance(receipt, dict) or receipt.get("temperature_c") != 25
            or receipt.get("reference_sha256") != reference_library["reference_sha256"]
            or receipt.get("missing_characterization") != [] or receipt.get("unmatched_points") != []):
        raise ValueError(error)
    points = table["points"]
    cells = set(points[0]["linked_cells"])
    if (not cells or not cells.issubset(receipt["cells"])
            or any(set(row["linked_cells"]) != cells for row in points)):
        raise ValueError(error)
    nominal_hash = receipt["characterized_sha256"]
    if (not re.fullmatch(r"[0-9a-f]{64}", nominal_hash)
            or [row["liberty_sha256"] for row in points if row["temperature_c"] == 25] != [nominal_hash]):
        raise ValueError(error)

    metrics = receipt["metrics"]
    timing = {"temperature_c": 25, "linked_cells": sorted(cells), "errors": {}}
    for metric in ("delay", "transition", "constraint", "leakage"):
        if metric == "constraint" and metric not in metrics:
            continue
        comparison = metrics[metric]
        samples = comparison["by_arc"]
        if comparison["samples"] != len(samples):
            raise ValueError(error)
        bounds = reference_library["nominal_qualification"]["bounds"]["delay" if metric == "constraint" else metric]
        absolute, relative = bounds["absolute_si"], bounds["relative"]
        errors = []
        covered = set()
        for sample in samples:
            cell = sample["cell"]
            if cell not in cells:
                continue
            reference, measured = sample["reference_si"], sample["characterized_si"]
            difference = abs(measured - reference)
            if (not math.isfinite(difference) or sample["within_bound"] is not True
                    or difference > absolute + relative * abs(reference)):
                raise ValueError(error)
            covered.add(cell)
            errors.append(difference)
        if metric != "constraint" and covered != cells:
            raise ValueError(error)
        if metric != "leakage" and errors:
            timing["errors"][metric] = {"samples": len(errors), "max_absolute_error_s": max(errors)}
    return timing


def logic_points(hw, name, table, declaration, where):
    clock = declaration.get("clock")
    if not isinstance(clock, str) or not clock:
        raise ValueError(f"{where}.clock: select the routed clock characterized in the file")
    reference_library = json.loads(_openroad_data(NOMINAL_CELL_RECORD).read_text())
    timing = nominal_logic_timing(table, reference_library, where)
    block = declaration.get("block")
    if not isinstance(block, str) or not block or block != table.get("top"):
        raise ValueError(f"{where}.block: name the matching installed routed implementation top")
    hashes = table.get("inputs_sha256", {})
    if not isinstance(hashes, dict):
        raise ValueError(f"{where}.file: expected routed implementation and activity hashes")
    for field, key in (("netlist_sha256", "netlist"), ("activity_sha256", "vcd")):
        expected = declaration.get(field)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected) or hashes.get(key) != expected:
            raise ValueError(f"{where}.{field}: supply the SHA-256 of the matching installed implementation or activity")
    nominal = json.loads(_openroad_data("logic_temperature_leakage.json").read_text())
    unit = hw.unit(name)
    if table["qualification"].get("voltage") != nominal["vdd"] or len({v for _, v in unit.vf_curve}) > 1:
        raise ValueError(f"{where}: logic characterization requires the compiled fixed nominal supply")
    return timing, [
        {"temperature_c": row["temperature_c"], "leakage_w": row["leakage_w"],
         "clock_period_s": row["clock_min_period_s"][clock]}
        for row in table["points"]
    ]


HOT_SRAM_CORNERS_C = (0, 25, 50, 75, 100, 105, 125)
HOT_SRAM_REFERENCE_C = 25


def hot_sram_record(table, digest, declaration, where):
    """Bind assembled corner records to the selected routed RC-extracted macro."""
    from noblewoods.backends import openram
    from noblewoods.backends import sram_stock_liberty
    from noblewoods.backends.sram_extraction import check_failed_corner, validate_measurement_record

    if table.get("schema") == sram_stock_liberty.COMPOSITE_SCHEMA:
        if declaration.get("file_sha256") != digest or "macro_manifest" in declaration:
            raise ValueError(f"{where}: give the accepted composite stock SRAM record and its SHA-256")
        try:
            rows = sram_stock_liberty.composite_rows(table)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{where}: invalid composite stock SRAM record ({error})") from None
        return {"source": table["source"], "sha256": digest, "reference_c": HOT_SRAM_REFERENCE_C,
                "stock_liberty": {"top": table["macro_top"], "area_um2": None,
                                  "area_source": "compiled OpenRAM macro area",
                                  "simulation_scope": table["simulation_scope"],
                                  "simulator": table["provenance"]["simulator"],
                                  "access_energy_basis": table["access_energy_basis"],
                                  "charged_access_basis": table["charged_access_basis"],
                                  "idle_power_basis": table["idle_power_basis"],
                                  "temperatures_c": list(sram_stock_liberty.CORNERS_C)},
                "rows": rows}
    if table.get("schema") == sram_stock_liberty.SCHEMA:
        if declaration.get("file_sha256") != digest or "macro_manifest" in declaration:
            raise ValueError(f"{where}: give the accepted stock Liberty record and its SHA-256")
        try:
            sram_stock_liberty.validate(table)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{where}: invalid stock Liberty record ({error})") from None
        fields = ("temperature_c", *sram_stock_liberty.METRICS)
        return {"source": table["source"], "sha256": digest, "reference_c": HOT_SRAM_REFERENCE_C,
                "stock_liberty": {"top": table["macro_top"], "area_um2": table["area_um2"],
                                  "area_source": ("compiled OpenRAM macro area" if table["area_um2"] is None
                                                  else "stock OpenRAM GDS boundary"),
                                  "simulation_scope": table["simulation_scope"],
                                  "simulator": table["provenance"]["simulator"],
                                  "temperatures_c": list(sram_stock_liberty.CORNERS_C)},
                "rows": [{key: row[key] for key in fields} for row in table["points"]]}
    if ("physical_macro" not in table and "extraction" not in table and not table.get("macro_config_sha256")
            and "macro_manifest" not in declaration):
        return None
    if "extraction" not in table:
        raise ValueError(f"{where}: hot SRAM timing, energy and idle require routed RC extraction evidence")
    if declaration.get("file_sha256") != digest:
        raise ValueError(f"{where}.file_sha256: give the accepted SHA-256 of the SRAM temperature record")
    organization = sram_organization()
    identity = {**organization, "process": "TT", "vdd": openram.load_table(organization["tech"])["conditions"]["vdd"]}

    def valid_digest(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None

    try:
        physical = table["physical_macro"]
        geometry = physical["geometry"]
        hashes = physical["artifacts_sha256"]
        top = physical["top"]
        width, height, area = (geometry[key] for key in ("width_um", "height_um", "area_um2"))
        if (any(type(table[key]) not in (int, float, str) or table[key] != value
                for key, value in identity.items())
                or not isinstance(top, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", top)
                or top != table["macro_top"]
                or set(hashes) != {"config", "spice", "gds", "lef"}
                or not all(map(valid_digest, hashes.values()))
                or hashes["config"] != table["macro_config_sha256"] or hashes["spice"] == table["netlist_sha256"]
                or not valid_digest(table["netlist_sha256"])
                or not all(map(positive, (width, height, area)))
                or not math.isclose(width * height, area, rel_tol=1e-9)
                or not valid_digest(table["qualification_sha256"])
                or not valid_digest(table["idle_driver_sha256"])):
            raise ValueError(f"{where}: native SRAM geometry, operating conditions or artifact identity differ")
        rows, failures = {}, {}
        evidence = {"liberty_sha256", "generated_config_sha256", "stimulus_sha256", "idle_stimulus_sha256"}
        artifact_root = Path(declaration["macro_manifest"]).resolve().parent
        manifest_digest, bindings = bind_sram_manifest(declaration, table, organization, where)
        for raw in table["points"]:
            temperature = raw["temperature_c"]
            if (type(temperature) not in (int, float) or temperature not in HOT_SRAM_CORNERS_C
                    or temperature in rows or raw.get("status", "qualified") != "qualified"
                    or raw["netlist_sha256"] != table["netlist_sha256"]
                    or not all(valid_digest(raw[key]) for key in evidence)):
                raise ValueError(f"{where}: invalid or mismatched SRAM measurements at {temperature!r} °C")
            measurements = {key: raw[key] for key in ("min_period_ns", "stimulus_period_ns", "read_delay_ns",
                            "qualified_read_delay_ns", "read_pj", "write_pj", "leakage_w")}
            if (not all(map(positive, measurements.values()))
                    or round(raw["stimulus_period_ns"], 3) != raw["min_period_ns"]
                    or not raw["read_delay_ns"] <= raw["qualified_read_delay_ns"] <= raw["stimulus_period_ns"]):
                raise ValueError(f"{where}: invalid qualified SRAM timing, energy or idle power at {temperature:g} °C")
            for operation in ("read", "write"):
                powers = raw[f"{operation}_power_w_by_value"]
                if set(powers) != {"0", "1"} or not all(map(positive, powers.values())):
                    raise ValueError(f"{where}: invalid SRAM {operation} power at {temperature:g} °C")
                energy = (math.fsum(powers.values()) / len(powers) - raw["leakage_w"]) * raw["stimulus_period_ns"] * 1e3
                if not math.isclose(energy, raw[f"{operation}_pj"], rel_tol=1e-9):
                    raise ValueError(f"{where}: SRAM {operation} energy disagrees with measured rail and idle power "
                                     f"at {temperature:g} °C")
            validate_measurement_record(raw, table, artifact_root, bindings=bindings)
            rows[temperature] = {"temperature_c": temperature, "read_delay_ns": raw["qualified_read_delay_ns"],
                                 "min_period_ns": max(raw["min_period_ns"], raw["stimulus_period_ns"]),
                                 **{key: raw[key] for key in ("read_pj", "write_pj", "leakage_w")}}
        for failure in table.get("failed_corners", ()):
            temperature, reason = failure["temperature_c"], failure["reason"]
            if (type(temperature) not in (int, float) or temperature not in HOT_SRAM_CORNERS_C
                    or temperature in rows or temperature in failures or not isinstance(reason, str) or not reason.strip()
                    or failure["netlist_sha256"] != table["netlist_sha256"] or not valid_digest(failure["evidence_sha256"])):
                raise ValueError(f"{where}: invalid or mismatched failed SRAM receipt at {temperature!r} °C")
            failures[temperature] = {key: failure[key] for key in
                                     ("temperature_c", "reason", "evidence_sha256", "netlist_sha256")}
            check_failed_corner(failure, table, artifact_root)
    except (AttributeError, KeyError, TypeError):
        raise ValueError(f"{where}: incomplete native SRAM layout or corner evidence") from None
    if missing := sorted(set(HOT_SRAM_CORNERS_C) - rows.keys() - failures.keys()):
        raise ValueError(f"{where}: require qualified or failed same-macro evidence at {missing} °C")
    if HOT_SRAM_REFERENCE_C not in rows:
        raise ValueError(f"{where}: the native SRAM needs a qualified measured 25 °C baseline")
    # The operating model uses the connected measured interval containing the
    # installed reference. A failed point breaks leakage and service coverage.
    lo = max((t for t in failures if t < HOT_SRAM_REFERENCE_C), default=-math.inf)
    hi = min((t for t in failures if t > HOT_SRAM_REFERENCE_C), default=math.inf)
    connected = [rows[t] for t in sorted(rows) if lo < t < hi]
    if len(connected) < 2:
        raise ValueError(f"{where}: the qualified SRAM baseline needs an adjacent qualified corner")
    return {"physical_macro": {"top": top, "geometry": geometry, "artifacts_sha256": hashes},
            "sha256": digest, "macro_manifest_sha256": manifest_digest,
            "source": table["source"], "extraction": table["extraction"],
            "reference_c": HOT_SRAM_REFERENCE_C, "rows": connected,
            "qualified_temperatures_c": sorted(rows), "failed_corners": [failures[t] for t in sorted(failures)]}


def bind_sram_manifest(declaration, table, organization, where):
    from noblewoods.backends import openram

    label = where.removesuffix(".file") + ".macro_manifest"
    if "macro_manifest" not in declaration:
        raise ValueError(f"{label}: native SRAM measurements require the routed macro manifest")
    path = Path(declaration["macro_manifest"])
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
        settings = manifest["settings"]
        physical = table["physical_macro"]
        expected = {"word_size": organization["word_bits"], "num_words": organization["words"],
                    "tech_name": organization["tech"], "num_banks": organization["banks"],
                    "num_rw_ports": 1, "num_r_ports": 0, "num_w_ports": 0,
                    "route_supplies": True, "perimeter_pins": True, "netlist_only": False, "trim_netlist": False,
                    "output_name": physical["top"], "delay_chain_stages": table["delay_chain_stages"]}
        matches = (
            manifest["openram"] == openram.load_table(organization["tech"])["provenance"]["versions"]["openram"]
            and all(type(settings[key]) is type(value) and settings[key] == value for key, value in expected.items())
            and type(expected["delay_chain_stages"]) is int and expected["delay_chain_stages"] > 0
            and manifest["top"] == physical["top"]
            and manifest["geometry"] == physical["geometry"]
            and all(manifest["artifacts"][kind]["sha256"] == digest
                    for kind, digest in physical["artifacts_sha256"].items()))
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: cannot read complete routed macro identity from {path.name}: {error}") from None
    if not matches:
        raise ValueError(f"{label}: routed macro organization, layout or artifact identity differs from the measurements")
    from noblewoods.backends.sram_extraction import check_extracted_record

    manifest_digest = sha256(raw).hexdigest()
    try:
        bindings = check_extracted_record(path, manifest, table, manifest_digest)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: incomplete or mismatched routed RC extraction: {error}") from None
    return manifest_digest, bindings


def hot_sram_baseline(record, word_bits):
    reference = next(row for row in record["rows"] if row["temperature_c"] == record["reference_c"])
    area = (record["stock_liberty"]["area_um2"] if "stock_liberty" in record
            else record["physical_macro"]["geometry"]["area_um2"])
    if area is None:
        from noblewoods.backends import openram

        area_mm2 = openram.macro(**sram_organization())["area_mm2"]
    else:
        area_mm2 = area * 1e-6
    return {"area_mm2": area_mm2,
            "min_period_ns": reference["min_period_ns"], "max_freq_ghz": 1 / reference["min_period_ns"],
            "clk_to_dout_ns": reference["read_delay_ns"], "leakage_w": reference["leakage_w"],
            "read_pj_per_bit": reference["read_pj"] / word_bits, "write_pj_per_bit": reference["write_pj"] / word_bits,
            "basis": {key: record.get("stock_liberty", {}).get("charged_access_basis", "measured incremental access")
                      for key in ("read_energy_pj", "write_energy_pj")},
            "error": {}, "source": record["source"]}


def memory_points(hw, name, table, digest, declaration, where):
    from noblewoods.backends import openram

    if set(declaration) - {"file", "macro_manifest", "file_sha256"}:
        raise ValueError(f"{where}: give the SRAM measurement record and, for native SRAM, its routed macro manifest")
    reference = hw.meta.get("thermal_sram_reference_c", {}).get(name)
    layout = hw.meta.get("fabric", {}).get("memory", {}).get(name, {})
    if reference is None or layout.get("cache") or layout.get("authored_rates"):
        raise ValueError(f"{where}: attach the SRAM record to a compiled OpenRAM tier")
    expected = {**sram_organization(), "process": "TT"}
    if any(table.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{where}.file: expected the installed {expected['words']} x {expected['word_bits']}-bit "
                         "single-bank 1RW macro")
    if table.get("vdd") != openram.load_table(expected["tech"])["conditions"]["vdd"]:
        raise ValueError(f"{where}.file: SRAM characterization voltage differs from its compiled nominal supply")
    if hot := hot_sram_record(table, digest, declaration, f"{where}.file"):
        installed = layout.get("sram_macro")
        if installed is None or any(installed.get(key) != hot.get(key) for key in ("sha256", "macro_manifest_sha256")):
            raise ValueError(f"{where}.file: the native SRAM record must identify the installed layout and baseline")
        return hot["reference_c"], hot["rows"], hot
    if table.get("delay_chain_stages") is not None:
        raise ValueError(f"{where}.file: expected the installed macro's OpenRAM technology delay chain")
    fields = ("temperature_c", "leakage_w", "min_period_ns", "read_delay_ns", "read_pj", "write_pj")
    rows = []
    for point in table["points"]:
        row = {key: point[key] for key in fields}
        if "qualified_read_delay_ns" in point:
            delay = point["qualified_read_delay_ns"]
            if not positive(delay) or delay < row["read_delay_ns"]:
                raise ValueError(f"{where}.file: qualified SRAM read delay must cover its Liberty delay")
            row["read_delay_ns"] = delay
        rows.append(row)
    metadata = {"failed_corners": table["failed_corners"]} if "failed_corners" in table else {}
    return reference, rows, metadata


def sram_organization():
    from noblewoods.evaluate import BITS_PER_BYTE
    from noblewoods.presets import tile_derivations as td

    word_bits = td.SRAM_WORD_BITS
    words = td.SRAM_MACRO_KB * 1024 * BITS_PER_BYTE // word_bits
    return {"tech": td.OPENRAM_TECH, "banks": 1, "ports": "1rw", "words": words, "word_bits": word_bits}


def load(hw, declarations):
    from noblewoods import backends

    if (hw.thermal.model is None and hw.meta.get("fabric") and backends.DEFAULT_THERMAL_MODEL == "hotspot"
            and not backends.hotspot_installed()):
        raise ValueError(f"{FIELD} needs the HotSpot thermal model, and HotSpot is not installed "
                         f"(run third_party/hotspot/install.sh)")
    if hw.thermal.model != "hotspot" or not hw.meta.get("fabric") or hw.meta["fabric"].get("wafer_stitch"):
        raise ValueError(f"{FIELD}: declare a HotSpot fabric package with per-component junction temperatures")
    tables = {}
    components = {"compute": {unit.name for unit in hw.compute}, "memory": {level.name for level in hw.memory}}
    for name, declaration in declarations.items():
        where = f"{FIELD}.{name}"
        kind, _, component = str(name).partition(":")
        if component not in components.get(kind, ()):
            raise ValueError(f"{where}: unknown installed component")
        table, digest = read_table(Path(declaration["file"]), where)
        try:
            if kind == "compute":
                timing, rows = logic_points(hw, component, table, declaration, where)
                if digest not in TRUSTED_ROUTED_LOGIC_TABLE_DIGESTS:
                    raise ValueError(f"{where}.file: installed routed logic requires a trusted table with complete "
                                     "nominal Liberty arc and point coverage, including applicable constraints")
                ref = timing["temperature_c"]
            else:
                ref, rows, metadata = memory_points(hw, component, table, digest, declaration, where)
        except (KeyError, TypeError, IndexError):
            raise ValueError(f"{where}.file: incomplete characterization table or unknown clock") from None
        temps = tuple(row["temperature_c"] for row in rows)
        if (len(temps) < 2 or any(type(t) not in (int, float) or not math.isfinite(t) for t in temps)
                or any(b <= a for a, b in zip(temps, temps[1:]))):
            raise ValueError(f"{where}.file: need at least two strictly increasing finite temperatures")
        if type(ref) not in (int, float) or not temps[0] <= ref <= temps[-1]:
            raise ValueError(f"{where}.file: the component reference temperature must be inside the table")
        for row in rows:
            incoming = {key: value for key, value in row.items() if key != "temperature_c"}
            if any(not positive(value) for value in incoming.values()):
                raise ValueError(f"{where}.file: invalid measurements at {row['temperature_c']:g} C")
            if kind == "memory" and row["read_delay_ns"] > row["min_period_ns"]:
                raise ValueError(f"{where}.file: SRAM read delay exceeds its cycle period")
        leakage = tuple((row["temperature_c"], row["leakage_w"]) for row in rows)
        if any(right[1] <= left[1] for left, right in zip(leakage, leakage[1:])):
            raise ValueError(f"{where}.file: leakage must increase across the measured temperatures")
        tables[name] = {"source": table["source"], "sha256": digest, "reference_c": ref,
                        "rows": rows, "leakage": leakage}
        if kind == "compute":
            tables[name]["nominal_timing"] = timing
        else:
            tables[name].update(metadata)
    return tables


def point_at(table, temperature):
    """Interpolate log-linearly for leakage and linearly for timing and access energy."""
    samples = table["rows"]
    axis = [row["temperature_c"] for row in samples]
    if not axis[0] <= temperature <= axis[-1]:
        raise ValueError(f"temperature {temperature:g} C is outside the characterization range")
    index = bisect_left(axis, temperature)
    if axis[index] == temperature:
        return dict(samples[index])
    left, right = samples[index - 1:index + 1]
    fraction = (temperature - axis[index - 1]) / (axis[index] - axis[index - 1])
    point = {key: value + fraction * (right[key] - value) for key, value in left.items()}
    point.update(temperature_c=temperature, leakage_w=at_temperature(table["leakage"], temperature))
    return point


def sram_service_range(table):
    """Return the temperature domain authorized for service on this installed macro."""
    from noblewoods.presets.tile_derivations import SRAM_JUNCTION_C

    low, high = (table["rows"][index]["temperature_c"] for index in (0, -1))
    return low, high if "physical_macro" in table or "stock_liberty" in table else min(high, SRAM_JUNCTION_C)


def clock_checks(points, frequencies_ghz):
    from noblewoods.evaluate import HZ_PER_GHZ, _REL_TOL

    checks = {}
    for name, frequency in frequencies_ghz.items():
        point = points.get(name)
        if not point or "status" in point:
            continue
        maximum = 1 / (point["period_bound_s"] * HZ_PER_GHZ)
        checks[name] = {"tested_ghz": frequency, "maximum_ghz": maximum,
                        "exceeded": frequency > maximum * (1 + _REL_TOL)}
    return checks


def internal_energy_sweep():
    """Internal-energy temperature record of the swept cells and the law applied to routed logic."""
    sweep = _openroad_data(CELL_INTERNAL_ENERGY).read_text()
    record = json.loads(sweep)
    curve, cells = _installed_internal_energy_law(sweep)
    return {**record, "swept_cells": list(cells), "assumption": INTERNAL_ENERGY_ASSUMPTION}, curve


def internal_ratio(curve, temperature):
    low, high = curve[0][0], curve[-1][0]
    if not low <= temperature <= high:
        raise ValueError(f"temperature {temperature:g} C is outside the internal energy sweep "
                         f"({low:g} to {high:g} C)")
    index = bisect_left(curve, temperature, key=itemgetter(0))
    t1, r1 = curve[index]
    if t1 == temperature:
        return r1
    t0, r0 = curve[index - 1]
    return r0 + (temperature - t0) / (t1 - t0) * (r1 - r0)


def check_spatial_energy_range(point):
    """Reject clock trials whose placed activity leaves the measured energy domain."""
    samples = point.get("logic_activity_temperature_samples", {})
    if samples and point["status"] == "within modeled junction limit":
        curve, _ = _installed_internal_energy_law()
        temperatures = [t for groups in samples.values() for group in groups for _, t in group]
        try:
            internal_ratio(curve, min(temperatures))
            internal_ratio(curve, max(temperatures))
        except ValueError as error:
            point.update(status="outside component characterization", reason=str(error),
                         spatial_energy_out_of_range=True)
    return point


def logic_energy_units(hw):
    idle = hw.meta.get("compute_powered_idle_internal_fraction", {})
    return [unit.name for unit in hw.compute if unit.internal_energy_fraction or unit.name in idle]


def _logic_target(hw):
    return next((f"host:{die['name']}" for die in hw.meta.get("fabric", {}).get("dies", ()) if die["role"] == "logic"),
                "host:compute")


def component_energy_targets(hw, targets=None):
    """Thermal target of each clock-domain handoff and charged clock tree with an internal/load split.

    A handoff heats the die that hosts its registers (thermal.place); a clock tree heats its member.
    """
    from noblewoods.clock_domains import bridge_component

    logic = _logic_target(hw)
    found = {}
    for pair, bridge in hw.meta.get("_clock_bridges", {}).items():
        if bridge.internal_fraction_word is None and bridge.internal_fraction_idle is None:
            continue
        host = f"host:{bridge.host}" if bridge.host is not None else logic
        if targets is not None and host not in targets:
            if not bridge.on_logic_die:
                continue
            host = logic
        found[bridge_component(pair)] = host
    # Clock trees are repriced only when the evaluation charges them (options.clock_distribution "charged").
    if "clock_tree_internal_ratio" in hw.meta:
        for member in clock_tree_internal_pj(hw):
            found[f"clock_tree:{member}"] = member
    return found


def clock_tree_internal_pj(hw):
    """Buffer internal energy per cycle per tile of each buffered in-tile clock tree member."""
    from noblewoods.derivations.clock_tree import domain_distribution

    if not hw.meta.get("_clock_domains"):
        return {}
    return {resource: member["buffer_internal_pj_per_cycle_per_tile"]
            for row in domain_distribution(hw).get("domains", {}).values()
            for resource, member in row["members"].items() if "buffer_internal_pj_per_cycle_per_tile" in member}


def clock_tree_energy_lines(detail):
    """Render the charged-tree receipt shared by the text reports."""
    if not detail:
        return ()
    return (
        f"Temperature-dependent clock-tree energy   {detail['status']}",
        f"Long-wire energy   {detail['long_wire_energy']}",
        f"Clock-tree nominal buffer internal fraction   {detail['nominal_internal_fraction']}",
        *(f"Clock-tree buffer internal ratio for {member}   {ratio}"
          for member, ratio in sorted(detail["internal_energy_ratio"].items())),
        *(f"Clock-tree member at nominal energy   {member} | {reason}"
          for member, reason in sorted(detail["nominal_members"].items())),
        f"Clock-tree energy derivation   {detail['derivation']}",
        f"Clock-tree buffer basis   {detail['buffer_cell_basis']}",
        f"Clock-tree temperature source   {detail['sweep']} ({detail['reference_c']:g} C reference)",
    )


def _report_clock_tree_energy(report, hw, sweep, curve, status, *, rejected_samples=None):
    tree = report.clock_domains.get("distribution", {})
    if not tree.get("charged"):
        return
    members = {name: (member, row["clock_ghz"] * member["tiles"])
               for row in tree["domains"].values() for name, member in row["members"].items()
               if "buffer_internal_pj_per_cycle_per_tile" in member}
    if not members:
        return
    internal = math.fsum(member["buffer_internal_pj_per_cycle_per_tile"] * cycles
                         for member, cycles in members.values())
    dynamic = math.fsum(member["energy_pj_per_cycle_per_tile"] * cycles for member, cycles in members.values())
    fraction = internal / dynamic
    ratios = hw.meta.get("clock_tree_internal_ratio", {})
    peak_c, peak_ratio = max(curve, key=lambda point: point[1])
    temperatures = report.thermal_detail.get("logic_temperature_c", {})
    rejected_samples = rejected_samples or {}
    minimum_c, maximum_c = curve[0][0], curve[-1][0]
    nominal = {}
    out_of_range = {}
    for member in sorted(members.keys() - ratios.keys()):
        key = f"clock_tree:{member}"
        temperature = temperatures.get(key)
        outside = sorted({sample for group in rejected_samples.get(key, ()) for _, sample in group
                          if not minimum_c <= sample <= maximum_c})
        if outside:
            out_of_range[member] = outside
            shown = ", ".join(map(str, outside))
            reason = f"placed samples outside characterized range ({shown} C)"
        elif temperature is None:
            reason = "member temperature unavailable"
        elif not minimum_c <= temperature <= maximum_c:
            reason = f"member temperature {temperature:g} C outside characterized range"
        else:
            reason = f"temperature repricing unavailable ({status})"
        nominal[member] = reason
    if status == "converged" and ratios:
        tree_status = f"buffer internal energy of {', '.join(sorted(ratios))} at the solved member temperature"
        if nominal:
            tree_status += "; remaining members use nominal energy"
    elif not ratios:
        tree_status = "nominal buffer internal energy" if status == "converged" else f"nominal buffer internal energy ({status})"
    else:
        tree_status = f"unqualified buffer internal-energy repricing ({status})"
    report.thermal_detail["clock_tree_energy"] = {
        "status": tree_status,
        "internal_energy_ratio": ratios, "nominal_internal_fraction": fraction,
        "nominal_members": nominal,
        **({"out_of_range_sample_temperature_c": out_of_range} if out_of_range else {}),
        "sweep": sweep["source"], "reference_c": sweep["reference_c"], "assumption": sweep["assumption"],
        "derivation": ("Sum Liberty internal energy for each clock buffer at its input slew and load. "
                       "Scale that part by the cell-law ratio at the member temperature. The remaining "
                       "dynamic energy is switched wire, buffer-input and leaf-pin capacitance times VDD squared."),
        "buffer_cell_basis": (f"{tree['buffer_cell']} uses the pointwise upper envelope of the swept "
                              f"{', '.join(sweep['swept_cells'])} cell ratios as a surrogate."),
        "long_wire_energy": ("Wire and pin C VDD² stay at their nominal value. The buffer internal-energy "
                             f"surrogate peaks at {peak_ratio}x at {peak_c:g} C within the sweep. "
                             "Temperature-dependent wire resistance belongs to the link timing model."),
    }


def temperature_energy_components(hw):
    return [f"compute:{name}" for name in logic_energy_units(hw)] + list(component_energy_targets(hw))


def link_driver_internal_fraction():
    """Largest internal share of a clock-buffer-class driver's dynamic energy on 1 mm of metal5.

    The CLKBUF_X3 Liberty internal energy at the wire plus receiver load, at the slowest tabulated input
    slew, against the wire and receiver C x VDD^2 charged each cycle.
    """
    from noblewoods._resources import resource_path
    from noblewoods.clock_htree import clock_cell

    cell = clock_cell()
    from noblewoods.techpack import data_file

    wire = json.loads(data_file("openroad.bus_wire_reference").read_text())
    load_ff = wire["per_mm_interior"]["c_total_ff"] + cell.input_ff
    internal_fj = max(cell.lookup("internal", slew, load_ff) for slew in cell.slew_ps)
    switching_fj = load_ff * cell.vdd ** 2
    return {"cell": "CLKBUF_X3", "load_ff": load_ff, "internal_fj_per_cycle": internal_fj,
            "switching_fj_per_cycle": switching_fj, "internal_fraction": internal_fj / (internal_fj + switching_fj)}


def nominal_component_statements(hw, curve):
    """Why the remaining dynamic components keep their nominal energy at temperature."""
    driver = link_driver_internal_fraction()
    spread = max(abs(1 - ratio) for _, ratio in curve)
    organization = sram_organization()
    declared = any(name.startswith("memory:") for name in hw.meta.get("thermal_component_characterization", {}))
    return {
        "sram": ("read and write energy and read latency at the solved bank temperature from the declared OpenRAM "
                 "record" if declared else
                 f"nominal: no OpenRAM temperature record of the installed {organization['words']} x "
                 f"{organization['word_bits']}-bit macro is committed; declare {FIELD} with one to price "
                 "accesses at the solved bank temperature"),
        "links": (f"load-dominated C x VDD^2, held at nominal: a {driver['cell']} driving 1 mm of metal5 and its "
                  f"receiver ({driver['load_ff']:.1f} fF) puts at most {driver['internal_fraction']:.1%} of its "
                  f"dynamic energy in cell internal energy, so the swept internal-energy law moves it by at most "
                  f"{driver['internal_fraction'] * spread:.2%}; wire resistance at temperature is modelled "
                  "separately"),
        "gpu": "unchanged: GPU baselines model the product from its datasheet, not from characterized cells",
        **({"handoffs": handoffs} if (handoffs := handoff_energy_reasons(hw)) else {}),
    }


def handoff_energy_reasons(hw):
    """Clock-domain handoffs, or parts of them, held at nominal energy, each with its reason."""
    from noblewoods.clock_domains import bridge_component

    reasons = {}
    for pair, bridge in hw.meta.get("_clock_bridges", {}).items():
        word, idle = bridge.internal_fraction_word, bridge.internal_fraction_idle
        if word is None and idle is None:
            reasons[bridge_component(pair)] = (f"nominal: the {bridge.style} crossing has no routed internal/switching "
                                               "power split")
        elif word is None and bridge.send_pj is not None:
            reasons[bridge_component(pair)] = ("word energy nominal: the charged lane power is a busy capture, which "
                                               "has no recorded internal/switching split; the clock-gate idle power "
                                               "is repriced")
    return reasons


def logic_energy_status(hw):
    """Status of temperature-dependent logic energy when no solved block temperature reprices it."""
    units = logic_energy_units(hw)
    return (f"not evaluated: the thermal result gives no block temperature for {', '.join(units)}"
            if units else LOGIC_ENERGY_STATUS)


def logic_temperatures(hw, targets, temperatures, active, *, activity=None, clocks=False, samples_by_component=None):
    """Weight operation temperatures by placed work and clock temperatures by installed banks."""
    units = (hw.meta.get("compute_powered_idle_internal_fraction", {}) if clocks else logic_energy_units(hw))
    places = {f"compute:{name}": f"compute:{name}" for name in units}
    if not clocks:
        places.update(component_energy_targets(hw, targets))
    means = {}
    for key, target in places.items():
        if activity is None:
            placed = [(block, 1.0 if clocks else area) for rank, blocks in targets.get(target, {}).items()
                      if rank < active for block, area in blocks.items()]
        else:
            placed = []
            for site, joules in activity.get(key, {}).items():
                for rank, blocks in targets[site].items():
                    if rank < active:
                        total = math.fsum(blocks.values())
                        placed.extend((block, joules * area / total) for block, area in blocks.items())
        if any(block not in temperatures for block, _ in placed):
            # A component with an unsolved active block keeps its declared energy
            # (logic_energy.no_block_temperature names it).
            continue
        samples = [(area, temperatures[block]) for block, area in placed]
        if (total := math.fsum(area for area, _ in samples)) > 0:
            means[key] = math.fsum(area * t for area, t in samples) / total
            if samples_by_component is not None:
                samples_by_component.setdefault(key, []).append([(area / total, t) for area, t in samples])
    return means


def logic_at_temperature(hw, temperatures, curve, *, activity_ratios=None):
    """Scale only the internal part of each split dynamic energy by the sweep ratio.

    Load switching energy is C x VDD^2 and stays at its routed value; leakage has its own law.
    """
    units = []
    applied = {}
    activity_ratios = activity_ratios or {}

    def ratio_for(name, temperature):
        if name in activity_ratios:
            return activity_ratios[name]
        return internal_ratio(curve, temperature)

    for unit in hw.compute:
        name = f"logic:{unit.name}"
        if name not in temperatures or not unit.internal_energy_fraction:
            units.append(unit)
            continue
        ratio = ratio_for(name, temperatures[name])
        changes = {}
        for key, fraction in unit.internal_energy_fraction.items():
            field_name, _, entry = key.partition(":")
            scale = 1 - fraction + fraction * ratio
            if entry:
                values = changes.setdefault(field_name, dict(getattr(unit, field_name)))
                values[entry] *= scale
            else:
                changes[field_name] = getattr(unit, field_name) * scale
        applied[unit.name] = ratio
        units.append(replace(unit, **changes))
    meta = hw.meta
    idle = meta.get("compute_powered_idle_internal_fraction", {})
    idle_ratios = {name: internal_ratio(curve, temperatures[f"idle:{name}"] if f"idle:{name}" in temperatures
                                       else temperatures[f"logic:{name}"])
                   for name in idle if f"idle:{name}" in temperatures or f"logic:{name}" in temperatures}
    powered = {name: watts * (1 - idle[name] + idle[name] * idle_ratios[name]) if name in idle_ratios else watts
               for name, watts in meta.get("compute_powered_idle_w", {}).items()}
    clock_sites = {}
    for name, fraction in idle.items():
        prefix = f"idle:{name}:site:"
        groups, packages = {}, {}
        for key, value in temperatures.items():
            if not key.startswith(prefix):
                continue
            active, rank, copies, site = key.removeprefix(prefix).split("/", 3)
            active, rank = int(active), int(rank)
            groups.setdefault(active, {}).setdefault(rank, {})[site] = internal_ratio(curve, value)
            packages[active] = int(copies)
        if groups:
            rated = meta["compute_powered_idle_w"][name]
            clock_sites[name] = {
                active: {rank: {site: rated / len(sites) * (1 - fraction + fraction * ratio)
                                for site, ratio in sites.items()} for rank, sites in ranks.items()}
                for active, ranks in groups.items()}
            population = sum(active * packages[active] for active in groups)
            idle_ratios[name] = (math.fsum(packages[active] * math.fsum(sites.values()) / len(sites)
                                          for active, ranks in groups.items() for sites in ranks.values()) / population)
            powered[name] = rated * (1 - fraction + fraction * idle_ratios[name])
    if idle_ratios:
        meta = {**meta, "compute_powered_idle_w": powered,
                "_compute_powered_idle_site_w": clock_sites,
                "_compute_powered_idle_ratios": idle_ratios,
                "_compute_powered_idle_reference_w": meta.get("_compute_powered_idle_reference_w",
                                                             meta["compute_powered_idle_w"])}
        for name, ratio in idle_ratios.items():
            applied.setdefault(name, ratio)
    from noblewoods.clock_domains import bridge_component

    bridges = {}
    for pair, bridge in meta.get("_clock_bridges", {}).items():
        key = bridge_component(pair)
        if f"logic:{key}" not in temperatures:
            bridges[pair] = bridge
            continue
        ratio = applied[key] = ratio_for(f"logic:{key}", temperatures[f"logic:{key}"])
        word, idle_share = bridge.internal_fraction_word, bridge.internal_fraction_idle
        bridges[pair] = replace(
            bridge, send_pj=bridge.send_pj if bridge.send_pj is None or word is None
            else bridge.send_pj * (1 - word + word * ratio),
            idle_clock_w=bridge.idle_clock_w if idle_share is None
            else bridge.idle_clock_w * (1 - idle_share + idle_share * ratio))
    trees = {}
    for name, temperature in temperatures.items():
        if name.startswith("logic:clock_tree:"):
            key = name.removeprefix("logic:")
            trees[key.removeprefix("clock_tree:")] = applied[key] = ratio_for(name, temperature)
    if bridges and bridges != meta.get("_clock_bridges"):
        meta = {**meta, "_clock_bridges": bridges}
    if trees:
        meta = {**meta, "clock_tree_internal_ratio": {**meta.get("clock_tree_internal_ratio", {}), **trees}}
    return replace(hw, compute=units, meta=meta), applied


def sram_at_temperature(hw, temperatures):
    from noblewoods.backends import openram

    organization = sram_organization()
    word_bits = organization["word_bits"]
    tables = hw.meta["thermal_component_characterization"]
    fields = {"energy_pj_per_bit": "read_pj_per_bit", "write_energy_pj_per_bit": "write_pj_per_bit",
              "latency_ns": "clk_to_dout_ns"}
    levels = []
    for level in hw.memory:
        name = f"memory:{level.name}"
        if name not in temperatures:
            levels.append(level)
            continue
        table = tables[name]
        macro = (hot_sram_baseline(table, word_bits) if "physical_macro" in table or "stock_liberty" in table
                 else openram.macro(**organization))
        point = point_at(table, temperatures[name])
        measured = {"energy_pj_per_bit": point["read_pj"] / word_bits,
                    "write_energy_pj_per_bit": point["write_pj"] / word_bits, "latency_ns": point["read_delay_ns"]}
        changes = {}
        for field, baseline in fields.items():
            original = getattr(level, field)
            if original is None or original < macro[baseline] - math.ulp(macro[baseline]):
                raise ValueError(f"{FIELD}.{name}: {field} must include the compiled OpenRAM macro contribution")
            changes[field] = max(0.0, original - macro[baseline]) + measured[field]
        levels.append(replace(level, **changes))
    return replace(hw, memory=levels)


def price_at_temperature(hw, options, price, *, temperature_unavailable=False):
    """Reprice SRAM access and split logic energy until the charged and solved temperatures agree."""
    from noblewoods.backends import physical_thermal
    from noblewoods.fixed_plan import independent_evaluation
    from noblewoods.dram_temperature import CLOCK_BUDGET_EXHAUSTED
    from noblewoods.thermal import assessment_budget, qualifies

    if options.get("clock_distribution") == "charged" and physical_thermal(hw):
        hw = replace(hw, meta={**hw.meta, "clock_tree_internal_ratio": {}})
    tables = hw.meta.get("thermal_component_characterization", {})
    temperatures = {name: row["reference_c"] for name, row in tables.items() if name.startswith("memory:")}
    logic_units = logic_energy_units(hw) if physical_thermal(hw) else []
    # Each repriced key and the logic_temperature_c entry the thermal result reports for it.
    reported = {f"logic:{name}": f"compute:{name}" for name in logic_units}
    idle_reported = {f"idle:{name}": f"compute:{name}" for name in logic_units
                     if name in hw.meta.get("compute_powered_idle_internal_fraction", {})}
    if physical_thermal(hw):
        reported.update({f"logic:{key}": key for key in component_energy_targets(hw)})
    if reported:
        sweep, curve = internal_energy_sweep()
        ratio_per_c = max(abs(right - left) / (hi - lo) for (lo, left), (hi, right) in zip(curve, curve[1:]))
        temperatures.update(dict.fromkeys((*reported, *idle_reported), sweep["reference_c"]))
    exclusions = set(options.get("exclude_terms", ())) | set(options.get("_default_exclude_terms", ()))
    replay = options.get("_fixed_plan")
    if not temperatures or "thermal" in exclusions or (reported and replay is not None and replay.pricing_only):
        # A pricing-only replay refuses a coupled HotSpot point before any probe solve starts.
        return price(hw, options)
    unresolved = set()

    def solved(report, *, enforce_range=False):
        points = report.thermal_detail.get("component_characterization", {})
        logic = report.thermal_detail.get("logic_temperature_c", {})
        activity = report.thermal_detail.get("logic_activity_temperature_c", {})
        clocks = report.thermal_detail.get("logic_clock_temperature_c", {})
        found = {name: points[name]["temperature_c"] for name in temperatures
                 if name in points and "status" not in points[name]}
        found.update({name: activity.get(key, logic[key]) for name, key in reported.items() if key in logic})
        found.update({name: clocks.get(key, logic[key]) for name, key in idle_reported.items() if key in logic})
        sites = report.thermal_detail.get("logic_clock_site_temperatures_c", {})
        for name, key in idle_reported.items():
            found.update({f"{name}:site:{site}": temperature for site, temperature in sites.get(key, {}).items()})
        samples = report.thermal_detail.get("logic_activity_temperature_samples", {})
        for name, key in reported.items():
            if key in samples:
                # Weight energy within a package and bound every active package population.
                try:
                    found[f"ratio:{name}"] = max(math.fsum(weight * internal_ratio(curve, t) for weight, t in group)
                                                 for group in samples[key])
                except ValueError:
                    if enforce_range:
                        raise
                    return {}
        return found

    def at_temperature(current):
        hardware = sram_at_temperature(hw, current) if tables else hw
        if not reported:
            return hardware, {}
        priced_temperatures = {k: v for k, v in current.items() if k not in unresolved and not k.startswith("ratio:")}
        ratios = {k.removeprefix("ratio:"): v for k, v in current.items() if k.startswith("ratio:")}
        return logic_at_temperature(hardware, priced_temperatures, curve, activity_ratios=ratios)

    def residual(current, next_temperatures):
        if current.keys() - unresolved != next_temperatures.keys():
            return math.inf
        return max((abs(next_temperatures[name] - t) / (ratio_per_c if name.startswith("ratio:") else 1.0)
                    for name, t in current.items() if name not in unresolved), default=0.0)

    # Each trial is a complete package assessment (operating point search and leakage balance) at
    # its own component temperatures, so it gets one assessment budget, unless the caller shares one.
    shared_budget = options.get("_thermal_budget")

    def assessed(options):
        return {**options, "_thermal_budget": shared_budget or assessment_budget()}

    def converge(current, pin=None):
        """Iterate one point (``pin``: one clock trial) until its charged and solved temperatures agree."""
        nonlocal unresolved
        trial = None
        for iteration in range(1, MAX_SERVICE_TRIALS + 1):
            try:
                hardware, ratios = at_temperature(current)
            except ValueError as error:
                if not reported:
                    raise
                return hw, {}, current, trial, iteration, str(error)
            if temperature_unavailable:
                unresolved = reported.keys() | idle_reported.keys()
                if unresolved:
                    hardware, ratios = at_temperature(current)
                return hardware, ratios, current, trial, iteration, None
            probe = {key: value for key, value in options.items()
                     if key not in ("_fixed_plan", "_mapping_observer", "assumption_sensitivity")}
            # A probe supplies only its thermal detail. Default and asserted-input diagnostics run with
            # their own budgets, so the reported point alone computes them and the probe result is unchanged.
            probe.update(_compute_defaults=False, _compute_assertions=False)
            if probe.get("_cache_window") is not None:
                probe["_cache_window"] = deepcopy(probe["_cache_window"])
            if pin is not None:
                probe["_clock_trial"] = pin
            with independent_evaluation():
                trial = price(hardware, assessed(probe))
            if trial.thermal_detail.get("clock_search_stop") == CLOCK_BUDGET_EXHAUSTED:
                return hardware, ratios, current, trial, iteration, None
            try:
                next_temperatures = solved(trial, enforce_range=True)
            except ValueError as error:
                return hw, {}, current, trial, iteration, str(error)
            for name in next_temperatures:
                if name not in current:
                    current[name] = 1.0 if name.startswith("ratio:") else sweep["reference_c"]
            if iteration == 1 and pin is None:
                # Thermal models without placed block temperatures leave these units at their declared energy.
                unresolved = (reported.keys() | idle_reported.keys()) - next_temperatures.keys()
                if unresolved:
                    hardware, ratios = at_temperature(current)
            difference = residual(current, next_temperatures)
            if not math.isfinite(difference) or difference <= TEMPERATURE_TOL_C or iteration == MAX_SERVICE_TRIALS:
                return hardware, ratios, current, trial, iteration, None
            current = {**current, **next_temperatures}

    def reprice_clock_search(point):
        """Price each clock trial the search rejected at its own solved temperatures, as the selected one is.

        A rejected trial that qualifies at its own converged temperatures ends the search there. Returns
        the pin for the reported evaluation, the point it prices, and a statement of how rejected trials
        were priced (None when the search rejected none)."""
        detail = point[3].thermal_detail or {}
        search, domain = detail.get("clock_search"), detail.get("clock_domain")
        if not search or not search["trials"] or not domain:
            return None, point, None
        nominal = search["trials"][0]["factor"]
        selected = domain["factor"]
        if timeout := next((receipt for receipt in search["trials"]
                            if receipt["status"] == CLOCK_BUDGET_EXHAUSTED), None):
            return {"factor": nominal, "receipts": {}, "unavailable": timeout}, point, None
        if len(search["trials"]) < 2 or any(receipt.get("dram_energy_missing") for receipt in search["trials"]):
            return None, point, None
        policy = options.get("thermal_policy") or hw.thermal.policy
        receipts = {}

        def kept(reason):
            return None, point, f"{reason}: rejected trials priced at the selected point's temperatures"

        for receipt in search["trials"]:
            clock = receipt["factor"]
            if clock == selected:
                break
            if receipt.get("spatial_energy_out_of_range"):
                receipts[clock] = {**receipt, "temperature_status": "outside characterized range"}
                continue
            tested = converge(start, {"factor": clock, "receipts": dict(receipts)})
            detail = tested[3].thermal_detail if tested[3] is not None else {}
            tested_trials = detail.get("clock_search", {}).get("trials", ())
            if timeout := next((trial for trial in tested_trials if trial["status"] == CLOCK_BUDGET_EXHAUSTED), None):
                pin = {"factor": nominal, "receipts": {}, "unavailable": timeout}
                return pin, tested if clock == nominal else converge(start, pin), None
            if tested_trials and tested_trials[-1].get("dram_energy_missing"):
                pin = {"factor": nominal, "receipts": {}}
                if clock != nominal:
                    pin["unavailable"] = {**tested_trials[-1], "factor": clock}
                    tested = converge(start, pin)
                return pin, tested, None
            if tested_trials and tested_trials[-1].get("spatial_energy_out_of_range"):
                receipts[clock] = {**tested_trials[-1], "temperature_status": "outside characterized range"}
                continue
            if tested[5]:
                return kept(f"the trial at clock factor {clock:g} is unqualified ({tested[5]})")
            if tested[3] is None:
                return kept(f"the trial at clock factor {clock:g} produced no evaluation")
            difference = residual(tested[2], solved(tested[3]))
            repriced = {**tested[3].thermal_detail["clock_search"]["trials"][-1],
                        "residual_c": difference if math.isfinite(difference) else None,
                        "temperature_status": ("converged" if difference <= TEMPERATURE_TOL_C else
                                               "temperature unavailable" if not math.isfinite(difference)
                                               else "did not converge")}
            receipts[clock] = repriced
            if repriced["temperature_status"] != "converged":
                return kept(f"the trial at clock factor {clock:g} {repriced['temperature_status']} "
                            f"after {tested[4]} temperature trials")
            if qualifies(repriced, policy):
                # The pinned evaluation assesses the selected clock itself; only rejected trials are receipts.
                del receipts[clock]
                selected, point = clock, tested
                break
        summary = "each rejected trial priced at its own converged temperatures"
        if any(receipt.get("spatial_energy_out_of_range") for receipt in receipts.values()):
            summary = "spatial rejections retained; other rejected trials priced at their own converged temperatures"
        return {"factor": selected, "receipts": receipts}, point, summary

    start = temperatures
    hardware, ratios, temperatures, trial, iteration, failure = converge(temperatures)
    unplaced = logic_energy_status(hw) if reported and unresolved.issuperset(reported) else None
    timed_out = trial is not None and trial.thermal_detail.get("clock_search_stop") == CLOCK_BUDGET_EXHAUSTED
    if unplaced and not tables and not timed_out:
        report = price(hw, options)
        if report.thermal_detail.keys() - {"installed_idle"}:
            report.thermal_detail["logic_energy_status"] = unplaced
            _report_clock_tree_energy(report, hw, sweep, curve, "member temperatures unavailable")
        return report
    if not failure and trial is not None:
        pin, (hardware, ratios, temperatures, _, iteration, _), rejected_pricing = reprice_clock_search(
            (hardware, ratios, temperatures, trial, iteration, None))
        if pin is not None:
            options = {**options, "_clock_trial": pin}
    else:
        rejected_pricing = None
    report = price(hardware, assessed(options))
    if rejected_pricing and (search := report.thermal_detail.get("clock_search")):
        if not any(trial.get("dram_energy_missing") for trial in search["trials"]):
            search["rejected_trial_pricing"] = rejected_pricing
    difference = residual(temperatures, solved(report))
    status = (f"unqualified: {failure}" if failure else "converged" if difference <= TEMPERATURE_TOL_C else
              "temperature unavailable" if not math.isfinite(difference) else "did not converge")
    # Publish in name order. Solved site temperatures can arrive in either order between runs.
    used = {name: temperatures[name] for name in sorted(temperatures)
            if name not in unresolved and not name.startswith("ratio:")}
    report.thermal_detail["component_service_feedback"] = {
        "status": status, "trials": iteration, "used_temperature_c": used,
        "residual_c": difference if math.isfinite(difference) else None,
        "tolerance_c": TEMPERATURE_TOL_C,
    }
    if reported:
        rejected_samples = trial.thermal_detail.get("logic_activity_temperature_samples") if failure and trial else None
        _report_clock_tree_energy(report, hardware, sweep, curve, status, rejected_samples=rejected_samples)
        report.thermal_detail["logic_energy"] = {
            "internal_energy_ratio": ratios,
            "compute_clock_internal_energy_ratio": hardware.meta.get("_compute_powered_idle_ratios", {}),
            "sweep": sweep["source"], "assumption": sweep["assumption"],
            "measurement_boundary": sweep["measurement_boundary"],
            "switching_energy": "Load switching energy C x VDD^2 is held at its routed value: it does not depend on "
                                "temperature to first order.",
            **({"no_block_temperature": sorted(name.removeprefix("logic:") for name in unresolved & reported.keys())}
               if unresolved & reported.keys() else {}),
            "nominal_components": nominal_component_statements(hw, curve),
        }
        report.thermal_detail["logic_energy_status"] = unplaced or (
            f"internal energy of {', '.join(sorted(ratios))} at the solved block temperature; load switching "
            "energy C x VDD^2 held fixed" if status == "converged" and ratios else
            f"not evaluated: temperature-dependent logic energy {status}")
        if status == "converged" and not unplaced and "logic_energy_basis" in report.thermal_detail:
            basis = report.thermal_detail["logic_energy_basis"]
            split = {reported.get(f"logic:{name}", name) for name in ratios}
            activity_sources = report.thermal_detail.get("logic_activity_sources", {})
            repriced = {destination for destination, sources in activity_sources.items() if split.issuperset(sources)}
            basis = logic_energy_basis(basis, split=split | repriced)
            for destination, sources in activity_sources.items():
                if destination in basis and destination not in repriced and split.intersection(sources):
                    basis[destination] = MIXED_ENERGY_BASIS
            report.thermal_detail["logic_energy_basis"] = basis
    if status != "converged" and report.feasible is True:
        report.feasible = None
        report.tokens_per_s = report.tokens_per_j = report.j_per_token = None
        report.thermal_checked = False
        report.terms["thermal"] = False
        message = f"Temperature-dependent component service {status}."
        report.warnings.append(message)
        report.thermal_detail.update(status="unqualified component service", reason=message)
    return report
