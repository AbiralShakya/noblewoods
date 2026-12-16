#!/usr/bin/env python3
"""Run a CharLib configuration at 25 C and qualify it before running any hot corners."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys

from validate_liberty import compare, group_units, load_bounds, sha256, tables, unit

REFERENCE_C = 25
TEMPERATURES_C = (0, 25, 50, 75, 100, 125)
THRESHOLD = re.compile(r"(\b(?:input|output|slew_(?:upper|lower))_threshold_pct_(?:rise|fall)\s*:\s*)([\d.]+)")


def charlib_inputs(config, root):
    cells = config["cells"]
    files = set()
    for cell in cells.values():
        properties = {**config["settings"].get("cell_defaults", {}), **cell}
        cell.update({key: properties[key] for key in ("netlist", "models")})
        cell["netlist"] = str((root / cell["netlist"]).resolve())
        cell["models"] = [
            str((root / model).resolve()) if isinstance(model, str)
            else [str((root / model[0]).resolve()), model[1]] for model in cell["models"]
        ]
        files.add(Path(cell["netlist"]))
        files.update(Path(model if isinstance(model, str) else model[0]) for model in cell["models"])
    return [{"file": path.name, "sha256": sha256(path)} for path in sorted(files)]


def characterize(args, config, temperature):
    import yaml
    from liberty.parser import parse_liberty

    config["settings"]["temperature"] = temperature
    config["settings"]["omit_on_failure"] = False
    yaml_path = args.work / f"charlib_{temperature:g}C.yaml"
    liberty = yaml_path.with_suffix(".lib")
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run([str(args.charlib), "run", str(yaml_path), "--output", str(liberty),
                    "--jobs", str(args.jobs)], cwd=args.work, check=True)
    # CharLib 2.1.0 uses fractional thresholds for its SPICE stimuli and
    # writes those fractions to Liberty. Liberty thresholds are percentages.
    def threshold(match):
        value = float(match[2])
        return match[1] + (f"{value * 100:g}" if 0 < value < 1 else match[2])

    library = parse_liberty(THRESHOLD.sub(threshold, liberty.read_text()))
    raw_energy = unit(config["settings"].get("units", {}).get("energy", "fJ"), "j")
    energy_ratio = raw_energy / group_units(library)["internal_energy"]
    if energy_ratio != 1:
        for cell in library.get_groups("cell"):
            for pin in cell.get_groups("pin"):
                for power in pin.get_groups("internal_power"):
                    for axis in power.groups:
                        if axis.group_name in {"rise_power", "fall_power", "power"}:
                            axis.set_array("values", axis.get_array("values") * energy_ratio)
    liberty.write_text(str(library) + "\n")
    if float(library["nom_temperature"]) != temperature:
        raise ValueError(f"{liberty.name}: incorrect nominal temperature")
    found = {str(cell.args[0]) for cell in library.get_groups("cell")}
    if found != set(config["cells"]):
        raise ValueError(f"{liberty.name}: cell inventory differs from the configured cells")
    return liberty, library


def check_conventions(reference, characterized):
    if group_units(reference) != group_units(characterized):
        raise ValueError("characterizer and reference use different Liberty units")
    keys = [key for key, _ in THRESHOLD.findall(str(reference))]  # includes every rise/fall threshold
    for raw in keys:
        key = raw.partition(":")[0].strip()
        if float(reference[key]) != float(characterized[key]):
            raise ValueError(f"{key}: characterizer and reference use different thresholds")
    if float(reference["nom_voltage"]) != float(characterized["nom_voltage"]):
        raise ValueError("characterizer and reference use different supply voltages")
    if float(reference.get("slew_derate_from_library", 1)) != float(characterized.get("slew_derate_from_library", 1)):
        raise ValueError("characterized Liberty uses a different slew derating")


def inventory(library):
    return sorted((key, axes, sorted(grid)) for key, axes, grid in tables(library))


def main():
    from liberty.parser import parse_liberty
    import yaml

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--charlib", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--typical", type=Path, required=True)
    parser.add_argument("--bounds", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sweep", action="store_true", help="run the other temperatures after qualification")
    args = parser.parse_args()
    args.work, args.charlib = args.work.resolve(), args.charlib.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    inputs = charlib_inputs(config, args.config.resolve().parent)
    bounds = load_bounds(args.bounds)
    reference = parse_liberty(args.typical.read_text())
    if float(reference["nom_temperature"]) != REFERENCE_C:
        parser.error("--typical must declare a nominal temperature of 25 C")
    nominal, library = characterize(args, config, REFERENCE_C)
    check_conventions(reference, library)
    report = compare(reference, library, bounds)
    report.update(bounds=bounds, bounds_sha256=sha256(args.bounds), temperature_c=REFERENCE_C,
                  voltage=float(reference["nom_voltage"]),
                  reference_sha256=sha256(args.typical), characterized_sha256=sha256(nominal))
    (args.work / "validation.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if not report["passed"]:
        parser.exit(1, f"25 C qualification failed. See {args.work / 'validation.json'}.\n")
    print("25 C qualification passed", flush=True)
    if not args.sweep:
        return
    nominal_inventory = inventory(library)
    files = []
    for temperature in TEMPERATURES_C:
        if temperature == REFERENCE_C:
            liberty = nominal
        else:
            liberty, corner = characterize(args, config, temperature)
            check_conventions(reference, corner)
            if inventory(corner) != nominal_inventory:
                raise ValueError(f"{temperature:g} C: cells, arcs or table grids differ from the qualified inventory")
        files.append({"temperature_c": temperature, "file": liberty.name, "sha256": sha256(liberty)})
    receipt = {k: v for k, v in report.items() if k != "metrics"}
    receipt["metrics"] = {key: {k: v for k, v in row.items() if k != "by_arc"}
                          for key, row in report["metrics"].items()}
    manifest = {
        "charlib_version": version("charlib"), "liberty_parser_version": version("liberty-parser"),
        "config_sha256": sha256(args.config), "spice_inputs": inputs,
        "qualification": receipt, "liberties": files,
    }
    (args.work / "liberties.json").write_text(json.dumps(manifest, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"characterize logic: {error}", file=sys.stderr)
        raise SystemExit(2)
