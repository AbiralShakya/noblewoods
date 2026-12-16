#!/usr/bin/env python3
"""Qualify the extracted Nangate45 inverter with lctime and ngspice before sweeping."""

from argparse import ArgumentParser
from importlib.metadata import version
from itertools import product
import json
import math
from pathlib import Path
import re
from shutil import which
import subprocess
import sys

from characterize_logic import REFERENCE_C, TEMPERATURES_C, check_conventions, inventory
from validate_liberty import compare, group_units, load_bounds, sha256, tables

CELL = "INV_X1"
STEP_S = 1e-13
SETTLE_S = 1e-9


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def falling_energy_summary(receipt):
    rows = [row for row in receipt["metrics"]["internal_energy"]["by_arc"] if row["field"] == "fall_power"]
    if not rows:
        return None
    worst = max(rows, key=lambda row: abs(row["signed_error_si"]))
    slew, load = worst["coordinate_si"]
    return {
        "samples": len(rows),
        "violations": sum(not row["within_bound"] for row in rows),
        "worst_absolute_error_point": {
            "input_slew_s": slew, "output_load_f": load,
            "measured_j": worst["characterized_si"], "reference_j": worst["reference_si"],
            "absolute_error_j": abs(worst["signed_error_si"]),
        },
    }


def nominal_table(receipt):
    """Store the sampled inverter grid without repeating each coordinate."""
    sample_rows = [row for metric in receipt["metrics"].values() for row in metric["by_arc"]]
    grid_rows = [row for row in sample_rows if row["coordinate_si"]]
    axes = [sorted(set(axis)) for axis in zip(*(row["coordinate_si"] for row in grid_rows))]
    values = {field: [row["characterized_si"] for row in sorted(
        (row for row in grid_rows if row["field"] == field), key=lambda row: row["coordinate_si"])]
        for field in sorted({row["field"] for row in grid_rows})}
    return {
        "source": "Nangate45 INV_X1 extracted netlist with nominal FreePDK45 VTL models",
        "temperature_c": receipt["temperature_c"], "voltage": receipt["voltage"],
        "spice_inputs": receipt["spice_inputs"], "reference_sha256": receipt["reference_sha256"],
        "measurement_boundary": receipt["measurement_boundary"],
        "characterized_sha256": receipt["characterized_sha256"], "lctime_version": receipt["lctime_version"],
        "ngspice_version": re.search(r"ngspice-\S+", receipt["ngspice_version"])[0],
        "input_slew_s": axes[0], "output_load_f": axes[1],
        "grid_order": "input slew then output load",
        "samples_si": values, "leakage_w": {row["when"]: row["characterized_si"]
                                            for row in sample_rows if row["field"] == "leakage"},
        "nominal_qualification": {
            "passed": receipt["passed"], "bounds": receipt["bounds"],
            "falling_output_energy": receipt["falling_output_energy"],
            "metrics": {name: {key: metric[key] for key in ("samples", "violations", "absolute_error_si")}
                        for name, metric in receipt["metrics"].items()},
        },
    }


def inverter_axes(reference):
    expected = ("input_net_transition", "total_output_net_capacitance")
    grids = {(axes, tuple(grid)) for key, axes, grid in tables(reference)
             if key[0] == CELL and key[3] != "leakage"}
    if len(grids) != 1:
        raise ValueError(f"{CELL}: expected shared rise, fall, transition and power axes")
    axes, grid = grids.pop()
    if axes != expected:
        raise ValueError(f"{CELL}: expected {expected}")
    return [sorted(set(axis)) for axis in zip(*grid)]


def prepare_template(reference, temperature, path):
    from copy import deepcopy

    lib = deepcopy(reference)
    cell = lib.get_group("cell", CELL)
    lib.groups = [group for group in lib.groups if group.group_name != "cell"] + [cell]
    cell.groups = [group for group in cell.groups if group.group_name != "leakage_power"]
    del cell["cell_leakage_power"]
    for pin in cell.get_groups("pin"):
        pin.groups = [group for group in pin.groups if group.group_name not in {"timing", "internal_power"}]
    lib["nom_temperature"] = temperature
    lib.get_group("operating_conditions", str(lib["default_operating_conditions"]))["temperature"] = temperature
    path.write_text(str(lib) + "\n")


# Integration window inferred from the shipped Nangate45 internal-energy tables (the characterizer does not
# document one): VDD work from the start of the input edge to the output's 90% swing point, an arc's negative
# rail work counted as zero, then static leakage over that window removed. The rising output also excludes the
# external load charge supplied within the window.
ENERGY_OUTPUT_FRACTION = 0.9


def crossing_time(t, v, level, rising, after):
    import numpy as np

    keep = t >= after
    t, v = t[keep], v[keep]
    hit = np.nonzero((v[1:] >= level) & (v[:-1] < level) if rising else (v[1:] <= level) & (v[:-1] > level))[0]
    if not len(hit):
        raise ValueError("inverter output did not cross the energy window threshold")
    i = hit[0]
    return float(t[i] + (level - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


def window_integral(t, y, a, b):
    import numpy as np

    grid = np.concatenate(([a], t[(t > a) & (t < b)], [b]))
    values = np.interp(grid, t, y)
    return float(np.sum((values[1:] + values[:-1]) * np.diff(grid)) / 2)


def simulate_power(args, spice, slew, load, voltage, temperature):
    """Measure rail energy per output edge with the external charge excluded."""
    import numpy as np

    start_fall, start_rise, end = (SETTLE_S, 3 * SETTLE_S, 5 * SETTLE_S)
    rail_ramp = slew / args.slew_fraction
    if rail_ramp >= SETTLE_S:
        raise ValueError("input edge exceeds the settling interval")
    middle = 2 * SETTLE_S
    waves = spice.with_name("supply.txt")
    data = f"""Extracted inverter supply energy and leakage
{chr(10).join(f'.include "{path}"' for path in [*args.model, spice])}
.temp {temperature}
Vdd vdd 0 {voltage}
Vin a 0 PWL(0 0 {start_fall:.16g} 0 {start_fall + rail_ramp:.16g} {voltage}
+ {start_rise:.16g} {voltage} {start_rise + rail_ramp:.16g} 0)
Xdut vdd 0 a z INV_X1
Cload z 0 {load:.16g}
.tran {STEP_S} {end:.16g} 0 {STEP_S}
.control
run
wrdata {waves} v(a) v(z) i(Vdd) i(Vin)
.endc
.end
"""
    deck = spice.with_name("supply.cir")
    deck.write_text(data)
    subprocess.run([args.ngspice, "-b", str(deck)], cwd=spice.parent, capture_output=True, text=True, check=True,
                   timeout=60)
    w = np.loadtxt(waves)
    t, va, vz, ivdd, ivin = w[:, 0], w[:, 1], w[:, 3], w[:, 5], w[:, 7]
    if not all(np.isfinite(w).all(axis=0)):
        raise ValueError(f"{temperature:g} C: incomplete inverter terminal measurements")
    rail, gate = -voltage * ivdd, -va * ivin

    def mean(y, a, b):
        return window_integral(t, y, a, b) / (b - a)

    low, high = mean(rail, SETTLE_S / 2, start_fall), mean(rail, middle + SETTLE_S / 2, start_rise)
    # DC input work is part of cell leakage. Use the rail-only idle baseline
    # for rail switching work, since the input driver is a separate source.
    leakage_low = low + mean(gate, SETTLE_S / 2, start_fall)
    leakage_high = high + mean(gate, middle + SETTLE_S / 2, start_rise)
    if min(leakage_low, leakage_high) <= 0:
        raise ValueError(f"{temperature:g} C: nonpositive inverter cell leakage")
    out_low, out_high = float(np.interp(start_rise, t, vz)), float(np.interp(end, t, vz))
    if not out_low < voltage / 2 < out_high:
        raise ValueError(f"{temperature:g} C: inverter did not reach both output states")
    fraction = ENERGY_OUTPUT_FRACTION
    energies = []
    for start, rising, before, after in ((start_fall, False, low, high), (start_rise, True, high, low)):
        stop = crossing_time(t, vz, voltage * (fraction if rising else 1 - fraction), rising, start)
        midpoint = start + rail_ramp / 2
        work = window_integral(t, rail, start, stop)
        if rising:
            work -= load * voltage * (float(np.interp(stop, t, vz)) - out_low)
        leakage = before * max(0.0, min(stop, midpoint) - start) + after * max(0.0, stop - midpoint)
        energies.append(max(0.0, work) - leakage)
    return (*energies, leakage_low, leakage_high)


def corner(args, reference, slews, loads, spice, temperature):
    from liberty.parser import parse_liberty
    from liberty.types import EscapedString, Group
    import numpy as np

    root = args.work / f"lctime-{temperature:g}C"
    root.mkdir(exist_ok=True)
    template, output = root / "template.lib", args.work / f"inv-{temperature:g}C.lib"
    # lctime 0.0.26's combinational StepWave uses a 0%-to-100% ramp.
    # Convert the reference's threshold-to-threshold axes for the stimulus.
    rail_ramps = [slew / args.slew_fraction for slew in slews]
    command = [str(args.lctime), "--liberty", str(template), "--cell", CELL, "--spice", str(spice),
               "--slew-times", ",".join(f"{x / 1e-9:.12g}" for x in rail_ramps),
               "--output-loads", ",".join(f"{x / 1e-12:.12g}" for x in loads),
               "--time-step", str(STEP_S), "--calc-mode", "worst", "--simulator", "ngspice-basic",
               "--workingdir", str(root), "--jobs", "1", "-o", str(output)]
    for model in args.model:
        command.extend(("--include", str(model)))
    retained = args.nominal_lctime if temperature == REFERENCE_C else None
    if retained is None:
        prepare_template(reference, temperature, template)
        with (args.work / f"lctime-{temperature:g}C.log").open("w") as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    library = parse_liberty((retained or output).read_text())
    check_conventions(reference, library)
    if float(library["nom_temperature"]) != temperature:
        raise ValueError("characterizer returned a different temperature")
    cell = library.get_group("cell", CELL)
    if cell.get_groups("leakage_power") or "cell_leakage_power" in cell:
        raise ValueError("raw lctime Liberty contains prepopulated leakage")
    pin = cell.get_group("pin", "ZN")
    power = pin.get_group("internal_power")
    scale = group_units(library)
    load_axis = np.array(loads) / scale["capacitance"]
    slew_axis = np.array(slews) / scale["time"]
    rail_axis = np.array(rail_ramps) / scale["time"]
    rounding = {"atol": 0.5e-6, "rtol": 4 * np.finfo(float).eps}
    for group in (pin.get_group("timing"), power):
        for table in group.groups:
            # The serializer in liberty-parser 0.0.29 prints six decimal places.
            if (not np.allclose(table.get_array("index_1"), load_axis, **rounding)
                    or not np.allclose(table.get_array("index_2"), rail_axis, **rounding)):
                raise ValueError(f"{table.group_name}: lctime changed the requested capacitance or rail ramp grid")
            table["index_1"] = [EscapedString(", ".join(f"{value:.15g}" for value in load_axis))]
            table["index_2"] = [EscapedString(", ".join(f"{value:.15g}" for value in slew_axis))]
    voltage = float(library["nom_voltage"]) * scale["voltage"]
    # lctime's power template places capacitance first and slew second.
    points = np.array([simulate_power(args, spice, slew, load, voltage, temperature)
                       for load, slew in product(loads, slews)]).reshape(len(loads), len(slews), 4)
    for index, label in enumerate(("fall_power", "rise_power")):
        table = power.get_group(label)
        table.set_array("values", points[:, :, index] / scale["internal_energy"])
    for index, state in enumerate(("!A", "A"), start=2):
        # Sample the same stable rail state at the smallest slew and load.
        state_power = float(points[0, 0, index]) / scale["leakage"]
        group = Group("leakage_power", args=[])
        group["when"], group["value"] = EscapedString(state), state_power
        cell.groups.append(group)
    cell["cell_leakage_power"] = sum(float(g["value"]) for g in cell.get_groups("leakage_power")) / 2
    output.write_text(str(library) + "\n")
    return output, library


def main():
    from liberty.parser import parse_liberty

    parser = ArgumentParser(description=__doc__)
    for name in ("lctime", "typical", "spice", "bounds", "work"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).absolute(), required=True)
    parser.add_argument("--model", type=lambda path: Path(path).resolve(), action="append", required=True)
    parser.add_argument("--nominal-lctime", type=Path,
                        help="resume using raw lctime nominal timing from the same netlist, models and command")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--temperature", type=float, choices=TEMPERATURES_C,
                        help="after nominal qualification, characterize one sweep temperature")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    reference = parse_liberty(args.typical.read_text())
    if float(reference["nom_temperature"]) != REFERENCE_C or float(reference["slew_derate_from_library"]) != 1:
        parser.error("use an unscaled typical Liberty at 25 C")
    slew_fractions = []
    for edge in ("rise", "fall"):
        lower = float(reference[f"slew_lower_threshold_pct_{edge}"])
        upper = float(reference[f"slew_upper_threshold_pct_{edge}"])
        if not 0 <= lower < upper <= 100 or lower + upper != 100:
            parser.error("lctime requires symmetric inverter slew thresholds")
        if any(float(reference[f"{pin}_threshold_pct_{edge}"]) != 50 for pin in ("input", "output")):
            parser.error("lctime requires 50% inverter input and output delay thresholds")
        slew_fractions.append((upper - lower) / 100)
    args.slew_fraction, fall_fraction = slew_fractions
    if args.slew_fraction != fall_fraction:
        parser.error("lctime requires the same output slew threshold span in both directions")
    slews, loads = inverter_axes(reference)
    source = args.spice.read_text()
    if not re.search(r"^\.subckt\s+INV_X1\s+VDD\s+VSS\s+A\s+ZN\s*$", source, re.I | re.M):
        parser.error("--spice must define INV_X1 with ports VDD VSS A ZN")
    spice = args.work / "inverter.sp"
    spice.write_text("* Extracted Nangate45 inverter\n" + source)
    args.ngspice = which("ngspice")
    if not args.ngspice:
        parser.error("ngspice must be on PATH for both lctime and the supply measurements")

    nominal_path, nominal = corner(args, reference, slews, loads, spice, REFERENCE_C)
    bounds = load_bounds(args.bounds)
    receipt = compare(reference, nominal, bounds)
    receipt.update(reference_sha256=sha256(args.typical), bounds_sha256=sha256(args.bounds), bounds=bounds,
                   characterized_sha256=sha256(nominal_path), temperature_c=REFERENCE_C,
                   voltage=float(reference["nom_voltage"]),
                   measurement_boundary={"leakage": "DC power at VDD and input",
                                         "internal_energy": "VDD work from input edge start to 90% output swing, floored at zero, less static leakage; the rise excludes external load charge"},
                   lctime_version=version("lctime"), liberty_parser_version=version("liberty-parser"),
                   ngspice_version=subprocess.check_output([args.ngspice, "--version"], text=True).strip(),
                   ngspice_launcher_sha256=sha256(Path(args.ngspice)),
                   **({"retained_nominal_timing_sha256": sha256(args.nominal_lctime)} if args.nominal_lctime else {}),
                   spice_inputs=[{"file": path.name, "sha256": sha256(path)} for path in (args.spice, *args.model)])
    falling = receipt["falling_output_energy"] = falling_energy_summary(receipt)
    write_json(args.work / "validation.json", receipt)
    write_json(args.work / "nominal.json", nominal_table(receipt))
    if not receipt["passed"]:
        if falling and falling["violations"]:
            worst = falling["worst_absolute_error_point"]
            print(
                f"{REFERENCE_C:g} C falling-output energy outside tolerance at "
                f"{falling['violations']} of {falling['samples']} points. "
                f"Worst absolute error {worst['absolute_error_j'] / 1e-15:.6f} fJ "
                f"at {worst['input_slew_s'] / 1e-12:g} ps and {worst['output_load_f'] / 1e-15:g} fF "
                f"(measured {worst['measured_j'] / 1e-15:.6f} fJ, "
                f"shipped {worst['reference_j'] / 1e-15:.6f} fJ). "
                "Temperature sweep requires nominal qualification.",
                file=sys.stderr,
            )
        parser.exit(1, "25 C inverter qualification failed. See validation.json.\n")
    if args.temperature is not None:
        path, library = ((nominal_path, nominal) if args.temperature == REFERENCE_C
                         else corner(args, reference, slews, loads, spice, args.temperature))
        if inventory(library) != inventory(nominal):
            raise ValueError(f"{args.temperature:g} C: characterized grid or arc inventory changed")
        write_json(args.work / f"corner-{args.temperature:g}C.json",
                   {"temperature_c": args.temperature, "file": path.name, "sha256": sha256(path),
                    "qualification_sha256": sha256(args.work / "validation.json")})
    if args.sweep:
        files = []
        nominal_grid = inventory(nominal)
        last_leakage = None
        for temperature in TEMPERATURES_C:
            path, library = ((nominal_path, nominal) if temperature == REFERENCE_C
                             else corner(args, reference, slews, loads, spice, temperature))
            if inventory(library) != nominal_grid:
                raise ValueError(f"{temperature:g} C: characterized grid or arc inventory changed")
            leakage = [float(g["value"]) for g in library.get_group("cell", CELL).get_groups("leakage_power")]
            if last_leakage is not None and any(a >= b for a, b in zip(last_leakage, leakage)):
                raise ValueError(f"{temperature:g} C: state leakage failed monotonicity")
            last_leakage = leakage
            files.append({"temperature_c": temperature, "file": path.name, "sha256": sha256(path)})
        for metric in receipt["metrics"].values():
            del metric["by_arc"]
        write_json(args.work / "liberties.json", {"qualification": receipt, "liberties": files})


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, subprocess.SubprocessError) as error:
        print(f"characterize inverter: {error}", file=sys.stderr)
        raise SystemExit(2)
