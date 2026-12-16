#!/usr/bin/env python3
"""Compare characterized Liberty data with a typical-corner reference on physical axes."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path
import re

TABLE_METRIC = {
    "cell_rise": "delay", "cell_fall": "delay",
    "rise_transition": "transition", "fall_transition": "transition",
    "rise_power": "internal_energy", "fall_power": "internal_energy",
    "rise_constraint": "constraint", "fall_constraint": "constraint",
}
METRICS = ("delay", "transition", "internal_energy", "leakage")
SI_PREFIX = {"": 1.0, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def attribute(group, name, default=None):
    value = group.get(name, default)
    return str(getattr(value, "value", value)).strip('"') if value is not None else None


def unit(value, dimension):
    match = re.fullmatch(rf"([\d.]+)\s*([{''.join(SI_PREFIX)}]?)({dimension})", str(value), re.I)
    if not match:
        raise ValueError(f"invalid Liberty unit {value!r} for {dimension}")
    return float(match[1]) * SI_PREFIX[match[2].lower()]


def group_units(lib):
    capacitance = lib["capacitive_load_unit"]
    scales = {"time": unit(attribute(lib, "time_unit"), "s"),
              "leakage": unit(attribute(lib, "leakage_power_unit"), "w"),
              "capacitance": unit("".join(str(part) for part in capacitance), "f"),
              "voltage": unit(attribute(lib, "voltage_unit"), "v")}
    # Match the LibertyReader convention used by the routed power analysis.
    scales["internal_energy"] = scales["capacitance"] * scales["voltage"] ** 2
    return scales


def condition(group):
    value = re.sub(r"\s+", "", attribute(group, "when", ""))
    # Conjunctions of named literals are insensitive to order. Preserve all
    # other expressions literally so ambiguous states cannot be paired.
    terms = value.split("&")
    return "&".join(sorted(terms)) if all(re.fullmatch(r"!?\w+", term) for term in terms) else value


def tables(lib):
    scales = group_units(lib)
    templates = {str(group.args[0]): group for group in lib.groups if group.group_name.endswith("_template")}
    for cell in lib.get_groups("cell"):
        name = str(cell.args[0])
        for group in cell.get_groups("leakage_power"):
            yield (name, "", "", "leakage", condition(group)), (), {(): float(group["value"]) * scales["leakage"]}
        for pin in cell.get_groups("pin"):
            for group in (*pin.get_groups("timing"), *pin.get_groups("internal_power")):
                for values in group.groups:
                    metric = TABLE_METRIC.get(values.group_name)
                    if not metric:
                        continue
                    field = values.group_name
                    if metric == "constraint":
                        field += ":" + attribute(group, "timing_type", "")
                    key = (name, str(pin.args[0]), attribute(group, "related_pin", ""), field, condition(group))
                    template = templates.get(str(values.args[0]))
                    axes = []
                    variables = []
                    if template:
                        for index in (1, 2, 3):
                            variable = attribute(template, f"variable_{index}")
                            if variable is None:
                                break
                            capacity = "capacitance" if "capacitance" in variable else "time"
                            owner = values if values.get(f"index_{index}") is not None else template
                            axes.append(tuple(float(x) * scales[capacity]
                                              for x in owner.get_array(f"index_{index}").flatten()))
                            # Liberty names the same input slew differently in timing and power templates.
                            variables.append("input_net_transition" if variable == "input_transition_time" else variable)
                    order = sorted(range(len(axes)), key=variables.__getitem__)
                    keys = [tuple(point[index] for index in order) for point in product(*axes)]
                    numbers = values.get_array("values").flatten()
                    if len(keys) != len(numbers) or len(set(keys)) != len(keys):
                        raise ValueError(f"{'/'.join(key)}: table values and axes disagree")
                    scale = scales["internal_energy" if metric == "internal_energy" else "time"]
                    yield key, tuple(variables[i] for i in order), dict(zip(keys, [float(x) * scale for x in numbers]))


def sample(grid, point):
    if point in grid:
        return grid[point]
    brackets = []
    for axis, where in zip(zip(*grid), point):
        knots = sorted(set(axis))
        if math.isclose(where, knots[0], rel_tol=1e-12):
            where = knots[0]
        elif math.isclose(where, knots[-1], rel_tol=1e-12):
            where = knots[-1]
        if where < knots[0] or where > knots[-1]:
            raise ValueError("point outside reference grid")
        if where in knots:
            brackets.append(((where, 1.0),))
        else:
            upper = bisect_right(knots, where)
            left, right = knots[upper - 1:upper + 1]
            fraction = (where - left) / (right - left)
            brackets.append(((left, 1 - fraction), (right, fraction)))
    return math.fsum(grid[tuple(k for k, _ in corner)] * math.prod(w for _, w in corner)
                     for corner in product(*brackets))


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {label: ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)] for label, p in
            (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
            } | {"min": ordered[0]}


def load_bounds(path):
    bounds = json.loads(path.read_text())
    if not isinstance(bounds, dict) or set(bounds) != set(METRICS) or any(
        not isinstance(row, dict) or set(row) != {"absolute_si", "relative"}
        or not all(type(x) in (int, float) and 0 <= x < math.inf for x in row.values()) for row in bounds.values()
    ):
        raise ValueError("bounds must declare finite nonnegative absolute_si and relative limits for each metric")
    return bounds


def compare(reference, characterized, bounds):
    reference_tables = defaultdict(list)
    for key, axes, grid in tables(reference):
        reference_tables[key[:-1]].append((key[-1], axes, grid))
    samples = defaultdict(list)
    issues = []
    coverage = defaultdict(int)
    characterized_cells = sorted(str(c.args[0]) for c in characterized.get_groups("cell"))
    characterized_keys = set()
    for key, axes, grid in tables(characterized):
        cell, pin, related_pin, field, when = key
        characterized_keys.add(key)
        metric = TABLE_METRIC.get(field.split(":", 1)[0], "leakage")
        candidates = [(state, points) for state, variables, points in reference_tables.get(key[:-1], ())
                      if axes == variables]
        exact = [points for state, points in candidates if state == when]
        matches = exact or ([points for _, points in candidates] if not when and metric != "leakage" else [])
        coverage[cell, metric] += len(grid)
        for coordinate, actual in grid.items():
            try:
                expected = max(sample(points, coordinate) for points in matches)
            except ValueError:
                issues.append({"arc": key, "coordinate_si": coordinate, "reason": "missing in-domain reference"})
                continue
            if not all(map(math.isfinite, (actual, expected))):
                raise ValueError(f"{'/'.join(key)}: nonfinite Liberty value")
            signed_error = actual - expected
            bound = bounds["delay" if metric == "constraint" else metric]
            limit = bound["absolute_si"] + bound["relative"] * abs(expected)
            samples[metric].append({
                "cell": cell, "pin": pin, "related_pin": related_pin, "field": field, "when": when,
                "coordinate_si": coordinate, "reference_si": expected, "characterized_si": actual,
                "signed_error_si": signed_error, "signed_relative_error": signed_error / abs(expected) if expected else None,
                "reference_reduction": "exact condition" if exact else "maximum over reference conditions",
                "within_bound": abs(signed_error) <= limit,
            })
    for cell in characterized_cells:
        for metric in METRICS:
            if not coverage[cell, metric]:
                issues.append({"cell": cell, "metric": metric, "reason": "cell has no characterized samples"})
    stats = {}
    metrics = (*METRICS, "constraint") if samples.get("constraint") else METRICS
    for metric in metrics:
        rows = samples[metric]
        rel = [row["signed_relative_error"] for row in rows if row["signed_relative_error"] is not None]
        stats[metric] = {
            "samples": len(rows), "zero_reference_samples": len(rows) - len(rel),
            "violations": sum(not row["within_bound"] for row in rows),
            "signed_relative_error": distribution(rel), "absolute_relative_error": distribution(list(map(abs, rel))),
            "absolute_error_si": distribution([abs(row["signed_error_si"]) for row in rows]),
            "by_arc": [dict(row) for row in rows],
        }
    omitted = []
    for key, states in reference_tables.items():
        if key[0] not in characterized_cells:
            continue
        for when, _, _ in states:
            if (*key, when) not in characterized_keys and (*key, "") not in characterized_keys:
                omitted.append((*key, when))
    return {
        "passed": (bool(characterized_cells) and not issues and not omitted
                   and all(row["samples"] and not row["violations"] for row in stats.values())),
        "cells": characterized_cells, "metrics": stats, "missing_characterization": omitted, "unmatched_points": issues,
    }


def main():
    from liberty.parser import parse_liberty

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--characterized", type=Path, required=True)
    parser.add_argument("--bounds", type=Path, required=True,
                        help="preregistered JSON with absolute_si and relative bounds for each metric")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        bounds = load_bounds(args.bounds)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    reference = parse_liberty(args.reference.read_text())
    characterized = parse_liberty(args.characterized.read_text())
    if any(float(lib["nom_temperature"]) != 25 for lib in (reference, characterized)):
        parser.error("both Liberty files must declare a nominal temperature of 25 C")
    if float(reference["nom_voltage"]) != float(characterized["nom_voltage"]):
        parser.error("nominal voltages differ between the characterized and reference Liberty files")
    result = compare(reference, characterized, bounds)
    result.update(temperature_c=25, voltage=float(reference["nom_voltage"]), bounds=bounds,
                  reference_sha256=sha256(args.reference), characterized_sha256=sha256(args.characterized),
                  bounds_sha256=sha256(args.bounds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
