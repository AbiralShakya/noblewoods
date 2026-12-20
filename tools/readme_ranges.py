"""Print or rewrite the README reference estimate rows from the examples.

Each README table names its quantities in its header. Language-model examples report tokens/s.
Examples whose workload is a single op graph report kernel calls/s and name the graph. The
power-delivery table reports the on-die grid result instead of a throughput.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\| \[([^\n]+?)\]\((?:\.\./)?(examples/[^)]+\.yaml)\) \|(.*)\|$")
HEADER = re.compile(r"^\| Example \|(.*)\|$")
TERMS = {"First access (µs)": ("memory_first_access", "Memory"),
         "Fill/drain (µs)": ("pipeline_fill_drain", "Pipeline"),
         "Hand-off (µs)": ("kernel_handoff", "Hand-off")}
RATES = {"tokens/s": "model", "calls/s": "kernel"}
DELIVERY = ("Worst grid drop (mV)", "DC drop check (mV)", "DC drop limit (mV)", "Supply current per chip (A)",
            "First droop budget (mV)", "First droop decap (nF)")


def op_graph(path):
    """Return the op graph an example runs, or None when its workload is a language model."""
    from noblewoods.spec import load_yaml

    data = load_yaml(ROOT / path)
    workloads = [data.get("workload"), *(stage.get("workload") for stage in data.get("stages") or ())]
    models = {workload["model"] for workload in workloads if isinstance(workload, dict) and workload.get("model")}
    if len(models) != 1:
        return None
    file = (ROOT / path).parent / next(iter(models))
    if file.suffix != ".json" or not file.is_file():
        return None
    graph = json.loads(file.read_text())
    return graph if "ops" in graph else None


def workload_text(graph):
    count, tokens = len(graph["ops"]), graph["tokens_per_step"]
    return f"{graph['name']} ({count} op{'s' * (count != 1)}, {tokens} token{'s' * (tokens != 1)} per call)"


def table_kind(headers):
    """Return the workload kind a table accepts: model, kernel or delivery."""
    kinds = {kind for header in headers for unit, kind in RATES.items() if header.endswith(unit)}
    if DELIVERY[0] in headers:
        kinds.add("delivery")
    if len(kinds) != 1:
        raise ValueError(f"README table header {headers}: expected exactly one of tokens/s, calls/s or grid drop")
    return kinds.pop()


def _rate(estimate, arm, per_call):
    point = estimate[arm]
    value = point["metrics"].get("tokens_per_s")
    if value is None:
        return "infeasible" if point["feasible"] is False else "unavailable"
    return f"{value / per_call:.6g}"


def _range(estimate, per_call):
    optimistic = _rate(estimate, "optimistic", per_call)
    if "realistic" in estimate:
        return optimistic, _rate(estimate, "realistic", per_call)
    low = _rate(estimate, "realistic_low", per_call)
    high = _rate(estimate, "realistic_high", per_call)
    if low == high == "unavailable":
        return optimistic, low
    return optimistic, f"{low} low / {high} high"


def _seconds(term, key):
    if not term or term.get(key) is None:
        return "n/a"
    partial = " partial" if term.get("status") == "incomplete" else ""
    return f"{term[key] * 1e6:.4g}{partial}"


def _delivery(result):
    """Return the evaluated on-die power-delivery summary of a design result."""
    rows = [result.get("constraints") or {}, *((stage.get("constraints") or {}) for stage in result.get("stages", ()))]
    found = [row["thermal"]["power_delivery"] for row in rows if (row.get("thermal") or {}).get("power_delivery")]
    if not found or found[0].get("status") == "unqualified":
        raise ValueError("the example reports no qualified on-die power-delivery result")
    return found[0]


def _delivery_cells(delivery):
    droop = delivery.get("first_droop") or {}
    millivolts = lambda value: "n/a" if value is None else f"{value * 1e3:.4g}"
    current = delivery["active_supplied_die_power_w_per_rank"] / delivery["vdd_v"]
    return {"Worst grid drop (mV)": millivolts(delivery["worst_grid_peak_drop_v"]),
            "DC drop check (mV)": millivolts(delivery["dc_drop_check_v"]),
            "DC drop limit (mV)": millivolts(delivery["max_dc_drop_v"]),
            "Supply current per chip (A)": f"{current:.4g}",
            "First droop budget (mV)": millivolts(droop.get("droop_budget_v")),
            "First droop decap (nF)": "n/a" if droop.get("decap_nf") is None else f"{droop['decap_nf']:.4g}"}


def cells(path, headers):
    from noblewoods.design import evaluate_config
    from noblewoods.spec import load_yaml

    kind = table_kind(headers)
    graph = op_graph(path)
    if kind == "model" and graph is not None:
        raise ValueError(f"{path}: runs the op graph {graph['name']!r}, not a language model; "
                         "list it in a calls/s table")
    if kind == "kernel" and graph is None:
        raise ValueError(f"{path}: runs a language model; list it in a tokens/s table")
    values = {}
    if graph is not None:
        values["Workload"] = workload_text(graph)
    disabled = load_yaml(ROOT / path).get("options", {}).get("estimate_range") is False
    if disabled and kind != "delivery":
        values.update({header: "Disabled" for header in headers if header.endswith(("tokens/s", "calls/s"))})
        return [values.get(header, "n/a") for header in headers]
    result = evaluate_config(ROOT / path)
    if kind == "delivery":
        values.update(_delivery_cells(_delivery(result)))
    else:
        per_call = graph["tokens_per_step"] if graph is not None else 1
        unit = "calls/s" if graph is not None else "tokens/s"
        values[f"Optimistic {unit}"], values[f"Realistic {unit}"] = _range(result["estimate_range"], per_call)
        terms = result.get("fixed_operation_time") or {}
        for header, (key, _) in TERMS.items():
            values[header] = _seconds(terms.get(key), "local_s")
        values["Dispatch (µs)"] = _seconds(terms.get("launch_dispatch"), "exposed_s")
        known = [(terms[key]["local_s"], label) for key, label in TERMS.values()
                 if terms.get(key) and terms[key].get("local_s") is not None]
        values["Largest known subtotal"] = max(known)[1] if known else "n/a"
    missing = [header for header in headers if header not in values]
    if missing:
        raise ValueError(f"{path}: no value for README column(s) {missing}")
    return [values[header] for header in headers]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the rows in docs/REFERENCE.md")
    parser.add_argument("--only", nargs="*", default=(), metavar="PATH", help="evaluate only these example rows")
    args = parser.parse_args(argv)
    readme = ROOT / "docs" / "REFERENCE.md"
    lines = readme.read_text().splitlines()
    headers = None
    for index, line in enumerate(lines):
        if header := HEADER.match(line):
            headers = [cell.strip() for cell in header.group(1).split("|")]
            continue
        match = ROW.match(line)
        if not match:
            continue
        label, path, _ = match.groups()
        if args.only and path not in args.only:
            continue
        lines[index] = f"| [{label}](../{path}) | " + " | ".join(cells(path, headers)) + " |"
        print(lines[index], flush=True)
    if args.write:
        readme.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
