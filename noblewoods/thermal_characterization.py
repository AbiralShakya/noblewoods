"""Connect temperature-characterization records to named physical components."""

from bisect import bisect_left
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from noblewoods.thermal_leakage import TEMPERATURE_TOL_C, at_temperature

FIELD = "hardware.thermal.characterization"
MAX_SERVICE_TRIALS = 6
LOGIC_ENERGY_STATUS = ("not evaluated: cell energy characterization does not yet reproduce "
                       "the reference library (32 of 49 points outside tolerance)")
# A table digest must attest independently verified coverage of every linked cell's
# nominal Liberty arc and table coordinate, including applicable constraints.
TRUSTED_ROUTED_LOGIC_TABLE_DIGESTS = frozenset()


def resolve_paths(thermal, root):
    declarations = thermal["characterization"]
    if not isinstance(declarations, dict) or not declarations:
        raise ValueError(f"{FIELD}: give a nonempty mapping keyed by compute:<unit> or memory:<tier>")
    resolved = {}
    for name, row in declarations.items():
        where = f"{FIELD}.{name}"
        allowed = {"file", "clock", "block", "netlist_sha256", "activity_sha256", "energy_field", "energy_keys"}
        if not isinstance(row, dict) or set(row) - allowed:
            raise ValueError(f"{where}: give a file and the implementation and activity fields for routed logic")
        file = row.get("file")
        if not isinstance(file, str) or not file.strip():
            raise ValueError(f"{where}.file: give a characterization file path")
        resolved[name] = {**row, "file": str((root / file).resolve())}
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
    from noblewoods._resources import resource_path

    clock = declaration.get("clock")
    if not isinstance(clock, str) or not clock:
        raise ValueError(f"{where}.clock: select the routed clock characterized in the file")
    reference_library = json.loads(resource_path("data", "openroad", "nangate45_inverter_nominal.json").read_text())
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
    nominal = json.loads(resource_path("data", "openroad", "logic_temperature_leakage.json").read_text())
    unit = hw.unit(name)
    if table["qualification"].get("voltage") != nominal["vdd"] or len({v for _, v in unit.vf_curve}) > 1:
        raise ValueError(f"{where}: logic characterization requires the compiled fixed nominal supply")
    return timing, [
        {"temperature_c": row["temperature_c"], "leakage_w": row["leakage_w"],
         "clock_period_s": row["clock_min_period_s"][clock]}
        for row in table["points"]
    ]


def memory_points(hw, name, table, declaration, where):
    from noblewoods.backends import openram

    if set(declaration) - {"file"}:
        raise ValueError(f"{where}: the SRAM record already declares its implementation and cycle characterization")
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
    if table.get("delay_chain_stages") is not None:
        raise ValueError(f"{where}.file: expected the installed macro's OpenRAM technology delay chain")
    fields = ("temperature_c", "leakage_w", "min_period_ns", "read_delay_ns", "read_pj", "write_pj")
    return reference, [{key: row[key] for key in fields} for row in table["points"]]


def sram_organization():
    from noblewoods.evaluate import BITS_PER_BYTE
    from noblewoods.presets import tile_derivations as td

    word_bits = td.SRAM_WORD_BITS
    words = td.SRAM_MACRO_KB * 1024 * BITS_PER_BYTE // word_bits
    return {"tech": td.OPENRAM_TECH, "banks": 1, "ports": "1rw", "words": words, "word_bits": word_bits}


def load(hw, declarations):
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
                ref, rows = memory_points(hw, component, table, declaration, where)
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


def sram_at_temperature(hw, temperatures):
    from noblewoods.backends import openram

    organization = sram_organization()
    macro = openram.macro(**organization)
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
        point = point_at(tables[name], temperatures[name])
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


def price_at_temperature(hw, options, price):
    """Reprice SRAM access until the charged and solved temperatures agree."""
    from noblewoods.fixed_plan import independent_evaluation
    from noblewoods.thermal import assessment_budget

    tables = hw.meta.get("thermal_component_characterization", {})
    temperatures = {name: row["reference_c"] for name, row in tables.items() if name.startswith("memory:")}
    exclusions = set(options.get("exclude_terms", ())) | set(options.get("_default_exclude_terms", ()))
    if not temperatures or "thermal" in exclusions:
        return price(hw, options)

    def solved(report):
        points = report.thermal_detail.get("component_characterization", {})
        return {name: points[name]["temperature_c"] for name in temperatures
                if name in points and "status" not in points[name]}

    def residual(next_temperatures):
        if temperatures.keys() != next_temperatures.keys():
            return math.inf
        return max(abs(next_temperatures[name] - t) for name, t in temperatures.items())

    budget = options.get("_thermal_budget") or assessment_budget()
    options = {**options, "_thermal_budget": budget}
    for iteration in range(1, MAX_SERVICE_TRIALS + 1):
        hardware = sram_at_temperature(hw, temperatures)
        probe = {key: value for key, value in options.items()
                 if key not in ("_fixed_plan", "_mapping_observer", "assumption_sensitivity")}
        if probe.get("_cache_window") is not None:
            probe["_cache_window"] = deepcopy(probe["_cache_window"])
        with independent_evaluation():
            trial = price(hardware, probe)
        next_temperatures = solved(trial)
        difference = residual(next_temperatures)
        if not math.isfinite(difference) or difference <= TEMPERATURE_TOL_C or iteration == MAX_SERVICE_TRIALS:
            break
        temperatures = next_temperatures
    report = price(hardware, options)
    difference = residual(solved(report))
    status = ("converged" if difference <= TEMPERATURE_TOL_C else
              "temperature unavailable" if not math.isfinite(difference) else "did not converge")
    report.thermal_detail["component_service_feedback"] = {
        "status": status, "trials": iteration, "used_temperature_c": temperatures,
        "residual_c": difference if math.isfinite(difference) else None,
        "tolerance_c": TEMPERATURE_TOL_C,
    }
    if status != "converged" and report.feasible is True:
        report.feasible = None
        report.tokens_per_s = report.tokens_per_j = report.j_per_token = None
        report.thermal_checked = False
        report.terms["thermal"] = False
        message = f"Temperature-dependent component service {status}."
        report.warnings.append(message)
        report.thermal_detail.update(status="unqualified component service", reason=message)
    return report
