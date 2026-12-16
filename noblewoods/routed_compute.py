"""Bind a declared compute implementation to an exact detailed-route capture."""

from collections.abc import Mapping
from functools import lru_cache
from hashlib import sha256
from math import isfinite

from noblewoods._resources import resource_path
from noblewoods.backends import openroad, openroad_vector
from noblewoods.rate_schema import _numeric_inputs

_MATRIX_GEOMETRY = ("tile_rows", "tile_columns", "tile_latency", "output_delay", "mac_pipeline_stages")
_ACCUMULATOR = {"int8": "int32", "bf16": "fp32"}
_VECTOR_FIELDS = {"vector_rates", "vector_instructions", "vector_resources", "vector_resource_width",
                  "energy_pj_per_vector_op", "exact_vector_instructions"}
_MATRIX_FIELDS = {"macs_per_pe_per_cycle", "accumulator_fmt", "fold_pipelining", "split_reduction",
                  "systolic_fill_cycles_by_format", "energy_pj_per_mac", "weight_load_pj_per_pe",
                  "stationary_write_energy_pj", "weight_load_mode", "weight_load_rows_per_cycle"}


@lru_cache
def _source_hash(filename):
    return sha256(resource_path("data", "openroad", filename).read_bytes()).hexdigest()


def _matrix(unit, binding):
    required = {"format", *_MATRIX_GEOMETRY}
    if (binding.keys() != required or not isinstance(binding["format"], str)
            or binding["format"] not in _ACCUMULATOR):
        raise ValueError("gemmini requires format and all five mesh geometry selectors")
    if not all(type(binding[key]) is int and binding[key] >= 0 for key in _MATRIX_GEOMETRY):
        raise ValueError("mesh geometry selectors must be nonnegative integers")
    fmt = binding["format"]
    catalog = openroad.matrix_catalog()
    for row in catalog["banks"]:
        if (row["dataflow"] == "weight_stationary"
                and (row["rows"], row["columns"]) == tuple(unit.get("shape") or ())
                and all(row[key] == value for key, value in binding.items())):
            break
    else:
        raise ValueError("no exact detailed-route Gemmini mesh for this shape, format and geometry")
    row = {**row, "capture_tools": catalog["capture_tools"],
           "configuration_sha256": catalog["configuration_sha256"]}
    energy = row["energy_pj_per_mac"]
    shift = row["weight_shift_pj_per_write"]
    fields = {
        "kind": "systolic", "mapper": "analytic", "dataflow": "weight_stationary",
        "macs_per_pe_per_cycle": {fmt: 1}, "accumulator_fmt": {fmt: _ACCUMULATOR[fmt]},
        "fold_pipelining": "none", "split_reduction": False, "weight_load_mode": "shift_chain",
        "weight_load_rows_per_cycle": 1,
        "systolic_fill_cycles_by_format": {fmt: row["fill_drain_cycles"]},
        "energy_pj_per_mac": {fmt: energy}, "weight_load_pj_per_pe": {fmt: shift},
        "stationary_write_energy_pj": {fmt: shift},
        "internal_energy_fraction": {
            f"energy_pj_per_mac:{fmt}": row["internal_pj_per_mac"] / energy,
            f"weight_load_pj_per_pe:{fmt}": row["weight_shift_internal_pj_per_write"] / shift,
            f"stationary_write_energy_pj:{fmt}": row["weight_shift_internal_pj_per_write"] / shift,
        },
    }
    return row, fields, openroad.DATA, catalog["upstream"], row["source"], row["fmax_ghz"]


def _vector(unit, binding):
    keys = openroad_vector.SELECTION
    if (binding.keys() != set(keys) or binding[keys[-1]] not in ("fp32", "fp32_bf16")
            or any(type(binding[key]) is not int or binding[key] < 1 for key in keys[:-1])):
        raise ValueError("fpnew requires positive lane, divider and pipeline counts and exact arithmetic")
    if unit.get("shape") or unit.get("dataflow", "native") != "native":
        raise ValueError("fpnew uses its declared lane resources and native instruction dataflow")
    bank, source = openroad_vector.vector_bank(*(binding[key] for key in keys))
    widths = {resource: bank[field] for resource, field in openroad_vector.RESOURCE_FIELDS.items()}
    instructions = bank["instructions"]
    rates = {op: widths[entry["resource"]] / entry["issue_cycles"] for op, entry in instructions.items()}
    energies = {op: entry["dynamic_pj"] for op, entry in instructions.items()}
    fractions = {f"energy_pj_per_vector_op:{op}": entry["internal_pj"] / entry["dynamic_pj"]
                 for op, entry in instructions.items() if entry.get("internal_pj") is not None and entry["dynamic_pj"]}
    fields = {
        "kind": "vector", "vector_rates": rates, "energy_pj_per_vector_op": energies,
        "vector_instructions": {op: entry["result_latency_cycles"] for op, entry in instructions.items()},
        "vector_resources": {op: entry["resource"] for op, entry in instructions.items()},
        "vector_resource_width": widths, "internal_energy_fraction": fractions,
        "exact_vector_instructions": True,
    }
    return bank, fields, openroad_vector.DATA, bank["upstream"], source, 1000 / bank["certified_period_ps"]


_IMPLEMENTATIONS = {"gemmini": _matrix, "fpnew": _vector}


def bind(unit, declaration, tech, aggregate_idle):
    """Return compiled fields, above-idle baseline and evidence for a named installed unit."""
    if not isinstance(declaration, Mapping) or not isinstance(declaration.get("implementation"), str):
        raise ValueError("expected an explicit routed implementation and its selectors")
    implementation = declaration["implementation"]
    if tech != "freepdk45" or declaration.get("corner") != "TypTyp":
        raise ValueError("routed captures require the declared FreePDK45 Nangate45 TypTyp corner")
    if implementation not in _IMPLEMENTATIONS:
        raise ValueError("implementation must name gemmini or fpnew")
    if aggregate_idle is not None:
        raise ValueError("component leakage and powered idle overlap the package static power boundary")
    if any(unit.get(key) for key in (
        "vf_curve", "power_limited_freq_ghz", "macs_per_s", "vector_ops_per_s", "flops_per_s", "dataflows",
        "dataflow_setup_cycles", "dataflow_setup_energy_pj", "clock_pj_per_cycle", "emulates",
        "systolic_columns_by_format", "pipeline_fill_drain_cycles", "gemm_tiling", "work_group",
        "output_drain_rows_per_cycle", "partial_sum_unit", "cta_issue_cycles", "cta_drain_cycles",
    )):
        raise ValueError("routed implementation conflicts with a separate execution, clock or dataflow contract")
    selectors = {key: val for key, val in declaration.items() if key not in ("implementation", "corner")}
    row, fields, filename, upstream, source, ceiling = _IMPLEMENTATIONS[implementation](unit, selectors)
    roles = {"matmul"} if implementation == "gemmini" else {"vector", "gather"}
    incompatible = _VECTOR_FIELDS if implementation == "gemmini" else _MATRIX_FIELDS
    if (incompatible.intersection(unit) or set(unit.get("executes", ())) - roles
            or unit.get("flops_per_cycle") or unit.get("energy_pj_per_flop") is not None):
        raise ValueError("routed implementation conflicts with the declared operation classes")
    count = unit.get("count", 1)
    clock = unit.get("freq_ghz")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if type(clock) not in (int, float) or not isfinite(clock) or not 0 < clock <= ceiling:
        raise ValueError(f"freq_ghz must be positive and at most {ceiling:g} for the routed capture")
    limit = unit.get("rate_ceiling_ghz", ceiling)
    if type(limit) not in (int, float) or not clock <= limit <= ceiling:
        raise ValueError("rate_ceiling_ghz must lie between the installed clock and the routed timing limit")
    fields.update({"rate_ceiling_ghz": limit, "leakage_w": count * row["leakage_w"]})
    for key, value in fields.items():
        if unit.get(key) is not None and unit[key] != value:
            raise ValueError(f"{key} conflicts with the routed implementation")
    installed = {**unit, **fields}
    idle = count * clock * row["idle_pj_per_cycle"] / 1000
    idle_fraction = row["idle_internal_pj_per_cycle"] / row["idle_pj_per_cycle"]
    manifest = {
        **declaration, "unit": unit["name"], "technology": tech, "platform": "nangate45", "source": source,
        "path": f"data/openroad/{filename}", "sha256": _source_hash(filename), "upstream": upstream,
        "capture_sha256": row.get("capture_sha256", row.get("sha256", {})),
        "tools": row["capture_tools"],
        "shape": unit.get("shape"), "dataflow": fields.get("dataflow", "native"),
        "scope": "Installed implementation. Operation activity is above clocked idle at the characterized corner.",
    }
    if "configuration_sha256" in row:
        manifest["configuration_sha256"] = row["configuration_sha256"]
    evidence = {}
    for field, value in _numeric_inputs(fields):
        # Geometry and textual selectors are attached to every measured input via the manifest.
        evidence[field] = {"kind": "characterized", "source": source, "value": value, "manifest": manifest}
    for field, value in (("characterized_leakage_w_per_instance", row["leakage_w"]),
                         ("characterized_idle_pj_per_cycle", row["idle_pj_per_cycle"]),
                         ("characterized_maximum_freq_ghz", ceiling)):
        evidence[field] = {"kind": "characterized", "source": source, "value": value, "manifest": manifest}
    evidence.setdefault("count", {"kind": "derived", "source": "Default for one declared compute instance.",
                                  "value": count, "inputs": []})
    for field, value, inputs in (
        ("rate_ceiling_ghz", limit, ["characterized_maximum_freq_ghz"]),
        ("leakage_w", fields["leakage_w"], ["count", "characterized_leakage_w_per_instance"]),
        ("powered_idle_w", idle, ["count", "freq_ghz", "characterized_idle_pj_per_cycle"]),
    ):
        evidence[field] = {"kind": "derived", "source": source, "value": value,
                           "inputs": [f"compute.{unit['name']}.{key}" for key in inputs], "manifest": manifest}
    if "count" in unit:
        evidence.pop("count")
    if "rate_ceiling_ghz" in unit:
        evidence.pop("rate_ceiling_ghz")
    return installed, idle, idle_fraction, evidence


def bind_compute(data):
    """Apply the common binding after input normalization and before ComputeUnit construction."""
    rows = data.get("compute", ())
    if not any("characterization" in row for row in rows):
        return data
    meta = dict(data.get("meta") or {})
    evidence = {}
    idle = dict(meta.get("compute_powered_idle_w", {}))
    fractions = dict(meta.get("compute_powered_idle_internal_fraction", {}))
    compute = []
    for record in rows:
        row = dict(record)
        if "characterization" in row:
            declaration = row.pop("characterization")
            name = row["name"]
            try:
                if name in idle or name in fractions:
                    raise ValueError("routed powered idle conflicts with the declared installed baseline")
                row, idle[name], fractions[name], fields = bind(
                    row, declaration, data.get("tech"), (data.get("package") or {}).get("static_power_w"))
            except ValueError as error:
                raise ValueError(f"hardware.compute.{name}.characterization: {error}") from error
            evidence.update({f"compute.{name}.{field}": entry for field, entry in fields.items()})
        compute.append(row)
    meta.update({
        "routed_compute_evidence": evidence, "compute_powered_idle_w": idle,
        "compute_powered_idle_internal_fraction": fractions,
    })
    return {**data, "compute": compute, "meta": meta}
