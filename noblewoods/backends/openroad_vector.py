"""Qualified Nangate45 vector-bank characterization from detailed routing and VCD."""

from functools import lru_cache
import json
import math
from pathlib import Path

from noblewoods._resources import resource_path
from noblewoods.techpack import data_file
from noblewoods.vector_recipes import RECIPE_COUNTS, RECIPES, recipe_latency

DATA = "nangate45_fpnew_characterization.json"
GEOMETRY = ("vector_lanes", "vector_dividers", "vector_pipeline_registers")
ARITHMETIC = "vector_arithmetic"
SELECTION = (*GEOMETRY, ARITHMETIC)
RESOURCE_FIELDS = {"lanes": "vector_lanes", "divider": "vector_dividers"}
# FPnew's fpnew_top datapath takes NUM_OPERANDS = 3 source operands per lane per issue
# (the FMA's a × b + c, src/fpnew_top.sv). This is the datapath width, an upper bound on
# the memory operands per issue: an accumulate operand held in registers moves none.
FMA_SOURCE_OPERANDS = 3


def _read():
    return _read_path(str(data_file("openroad.fpnew")))


@lru_cache
def _read_path(path_str):
    path = Path(path_str)
    try:
        data = json.loads(path.read_text())
        if data["platform"] != "nangate45" or data["schema_version"] != 2 or not data["banks"]:
            raise ValueError("expected schema version 2 and at least one Nangate45 bank")
        return data
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"logic.vector_lanes: cannot load data/openroad/{DATA}: {error}") from None


def _number(record, key, *, zero=False):
    value = record[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and not value):
        raise ValueError(f"{key} must be a finite {'nonnegative' if zero else 'positive'} number")
    return value


def _geometry(record):
    for key in GEOMETRY:
        if type(record[key]) is not int or record[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    arithmetic = record.get(ARITHMETIC, "fp32")
    if arithmetic not in ("fp32", "fp32_bf16"):
        raise ValueError(f"{ARITHMETIC} must be fp32 or fp32_bf16")
    return (*[record[key] for key in GEOMETRY], arithmetic)


def _bank(raw):
    _geometry(raw)
    for key in ("certified_period_ps", "core_area_um2", "cell_area_um2", "leakage_w", "idle_pj_per_cycle"):
        _number(raw, key)
    for key in ("setup_slack_ns", "hold_slack_ns", "route_violations"):
        _number(raw, key, zero=True)
    if raw["route_violations"] or raw["cell_area_um2"] > raw["core_area_um2"]:
        raise ValueError("bank must be detailed-route DRC clean with cells inside the core")
    instructions = raw["instructions"]
    for opcode, resource in (("fma", "lanes"), ("div", "divider"), ("sqrt", "divider")):
        if instructions.get(opcode, {}).get("resource") != resource:
            raise ValueError(f"instructions.{opcode} must run on {resource}")
    for opcode, record in instructions.items():
        resource = record["resource"]
        if resource not in RESOURCE_FIELDS:
            raise ValueError(f"{opcode}: invalid instruction resource {resource!r}")
        for key in ("issue_cycles", "result_latency_cycles"):
            if type(record[key]) is not int or record[key] < 1:
                raise ValueError(f"{opcode}: {key} must be a positive integer")
        energy = record["dynamic_pj"]
        width = raw[RESOURCE_FIELDS[resource]]
        lowest = -raw["idle_pj_per_cycle"] * record["issue_cycles"] / width
        if type(energy) not in (int, float) or not math.isfinite(energy) or energy < lowest:
            raise ValueError(f"{opcode}: incremental energy implies negative active bank energy")
    return raw


def operation_recipes(instructions, widths):
    """Price useful composite operations and show their independent-input ceilings."""
    latency = {op: row["result_latency_cycles"] for op, row in instructions.items()}
    recipes = {}
    for name, counts in RECIPE_COUNTS.items():
        issue = {}
        energy = 0
        for op, amount in counts.items():
            record = instructions[op]
            resource = record["resource"]
            issue[resource] = issue.get(resource, 0) + amount * record["issue_cycles"]
            energy += amount * record["dynamic_pj"]
        recipes[name] = {
            "instructions": counts,
            "issue_cycles_by_resource": issue,
            "ideal_results_per_cycle": min(widths[resource] / cycles for resource, cycles in issue.items()),
            "dependency_cycles": recipe_latency(RECIPES[name], latency),
            "dynamic_pj": energy,
        }
    return recipes


def internal_energy(raw):
    """OpenSTA cell-internal part of each instruction's incremental energy and of idle energy.

    An instruction's energy is its activity window above the idle window, per retired result. The
    window whose total matches the instruction energy gives the internal part over the same span.
    """
    idle = raw["idle"]
    idle_power = idle["power_w"]["total"]
    period_s = idle["period_ps"] * 1e-12
    idle_split = (idle_power["internal_w"] + idle_power["switching_w"]) * period_s * 1e12
    if not math.isclose(idle_split, raw["idle_pj_per_cycle"], rel_tol=1e-6):
        raise ValueError("idle power split must sum to idle_pj_per_cycle")
    internal = {}
    for opcode, record in raw["instructions"].items():
        for group in raw.get("activity", {}).values():
            window = group.get(opcode)
            if not window or not window.get("retired_in_window"):
                continue
            per_result = window["window_cycles"] / window["retired_in_window"]
            total = (window["dynamic_pj_per_cycle"] - idle["dynamic_pj_per_cycle"]) * per_result
            if math.isclose(total, record["dynamic_pj"], rel_tol=1e-9, abs_tol=1e-12):
                power = window["power_w"]["total"]
                internal[opcode] = ((power["internal_w"] - idle_power["internal_w"])
                                    * window["period_ps"] * 1e-12 * per_result * 1e12)
                break
    return internal, idle_power["internal_w"] * period_s * 1e12


def vector_catalog():
    """Qualified bank organizations and the configured default."""
    data = _read()
    try:
        choices = [_bank(row) for row in data["banks"]]
        dimensions = [_geometry(row) for row in choices]
        if len(set(dimensions)) != len(dimensions) or _geometry(data["defaults"]) not in dimensions:
            raise ValueError("bank geometries must be unique and include the default")
        banks = []
        for row in choices:
            bank = {key: value for key, value in row.items()
                    if key not in ("timing", "idle", "mixed", "activity", "operands", "equivalence")}
            bank.setdefault(ARITHMETIC, "fp32")
            bank["upstream"] = data["upstream"]
            bank["capture_tools"] = {**data["tools"], **row.get("tool_versions", {})}
            bank["recipes"] = operation_recipes(
                row["instructions"], {resource: row[field] for resource, field in RESOURCE_FIELDS.items()})
            internal, bank["idle_internal_pj_per_cycle"] = internal_energy(row)
            bank["instructions"] = {op: {**record, **({"internal_pj": internal[op]} if op in internal else {})}
                                    for op, record in row["instructions"].items()}
            for recipe in bank["recipes"].values():
                if all(op in internal for op in recipe["instructions"]):
                    recipe["internal_pj"] = sum(amount * internal[op] for op, amount in recipe["instructions"].items())
            banks.append(bank)
        return {"defaults": dict(zip(SELECTION, _geometry(data["defaults"]))), "source": data["source"],
                "upstream": data["upstream"], "banks": banks,
                "reference_sensitivity": data.get("reference_sensitivity", [])}
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"logic.vector_lanes: invalid characterization in data/openroad/{DATA}: {error}") from None


def vector_bank(lanes=None, dividers=None, pipeline=None, arithmetic=None):
    requested = dict(zip(SELECTION, (lanes, dividers, pipeline, arithmetic)))
    for name in GEOMETRY:
        count = requested[name]
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError(f"logic.{name} must be a positive integer")
    if arithmetic is not None and arithmetic not in ("fp32", "fp32_bf16"):
        raise ValueError(f"logic.{ARITHMETIC} must be fp32 or fp32_bf16")
    catalog = vector_catalog()
    matches = [row for row in catalog["banks"]
               if all(count is None or row[name] == count for name, count in requested.items())]
    # Unspecified fields prefer the default, then the first qualified alternative
    # in catalog order. A partial selection cannot assemble a synthetic geometry.
    matches.sort(key=lambda row: sum(row[name] != catalog["defaults"][name] for name in SELECTION))
    if matches:
        return matches[0], catalog["source"]
    fields = ", ".join(f"logic.{key}={value}" for key, value in requested.items() if value is not None)
    allowed = ", ".join(str(_geometry(row)) for row in catalog["banks"])
    raise ValueError(f"{fields}: no qualified bank; choose (lanes, dividers, pipeline registers, arithmetic) from {allowed}")
