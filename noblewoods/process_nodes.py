"""Resolve physical characterization from the process of the owning die."""

from dataclasses import dataclass
from functools import lru_cache
import json
from math import isclose, isfinite

from noblewoods._resources import resource_path
from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml


class ProcessCapabilityError(ValueError):
    def __init__(self, field, reason):
        self.field = field
        self.reason = reason
        super().__init__(f"{field}: {reason}")


@dataclass(frozen=True)
class ProcessNode:
    name: str
    nominal_nm: int
    openroad_platform: str
    logic_library: str
    openram_technology: str | None
    wiring_technology: str | None
    cost_scenario_nm: int | None
    serving_layer: str | None
    routing_label: str
    routing_roles: dict | None = None
    routed_compute: dict | None = None

    def require(self, lane, field):
        value = getattr(self, lane)
        if value is None:
            descriptions = {
                "openram_technology": "SRAM macro area, timing, activity energy and leakage",
                "wiring_technology": "signal wires and link cells",
                "cost_scenario_nm": "a wafer cost and yield scenario",
                "serving_layer": "a serving adapter routing layer",
            }
            raise ProcessCapabilityError(field, f"{self.name} lacks characterization for {descriptions[lane]}")
        return value


_NODES = {
    name: ProcessNode(name, **{key: value for key, value in declaration.items() if key != "source"})
    for name, declaration in load_yaml(HW_DIR.parent / "fabric" / "process_nodes.yaml").items()
}


def process_node(value, field):
    if not isinstance(value, str) or value not in _NODES:
        raise ValueError(f"{field}: expected a process node from {', '.join(_NODES)}, got {value!r}")
    return _NODES[value]


def on_die_node(value, host, field):
    node = process_node(value, field)
    if node != host:
        raise ValueError(f"{field}: {node.name} cannot implement a block on a {host.name} die; "
                         "place it on a separate die and declare its interface")
    return node


def registered_wire_process(technology):
    return next((node for node in _NODES.values()
                 if node.routing_roles and node.wiring_technology == technology), None)


def validate_process_evidence(components):
    def nonnegative(value):
        return type(value) in (int, float) and isfinite(value) and value >= 0

    for name, row in components.items():
        field = f"process.components.{name}"
        route = row.get("route")
        if route:
            timing = route.get("period_ns", row.get("operating_point", {}).get("clock_ghz"))
            if (not all(nonnegative(route.get(key)) for key in ("setup_slack_ns", "hold_slack_ns"))
                    or not nonnegative(timing) or not timing
                    or type(route.get("detailed_route_violations")) is not int
                    or route["detailed_route_violations"] != 0):
                raise ValueError(f"{field}.route: a positive clock, nonnegative slacks and zero route violations are required")
            if not row.get("activity"):
                raise ValueError(f"{field}.activity: a routed profile needs checked switching activity")
        if "operating_point" in row and "activity" in row:
            operating = row["operating_point"]
            lanes = operating["lanes"]
            for activity in row["activity"]:
                start, stop = activity["window_ps"]
                checked = activity["bits_checked"]
                period = activity["period_ps"]
                slots = activity["clock_slots"]
                p = activity["internal_w"] + activity["wire_switching_w"]
                if (checked <= 0 or checked != lanes * (slots - activity["fill_slots"])
                        or not isclose(period / 1000, 1 / operating["clock_ghz"])
                        or stop - start != slots * period
                        or activity["transitions"] != activity["capture_transitions"]
                        or not 0 <= activity["transitions"] <= checked
                        or activity["vcd_annotated_pins"] <= 0 or not nonnegative(p)
                        or not isclose(activity["dynamic_pj_per_useful_bit"], p * (stop - start) / checked)):
                    raise ValueError(f"{field}.activity: input, capture, power and useful-bit windows must reconcile")
        loaded_line = row.get("loaded_line_check", {})
        bounds = {}
        for point in loaded_line.get("points", ()):
            if (not point["passed"] or not 0 < point["voltage_median_ps"] <= point["bound_ps"]
                    or not isclose(point["bound_ps"], 2 * point["first_moment_ps"])):
                raise ValueError(f"{field}.loaded_line_check: the numerical median bound failed")
            bounds[point["length_um"]] = point["bound_ps"]
        for point in loaded_line.get("environment_comparison", {}).get("points", ()):
            bare, shielded = point["bare_median_ps"], point["stripline_median_ps"]
            bound = bounds.get(point["length_um"], 0)
            if (not point["stripline_budget_contains_both"] or not 0 < min(bare, shielded)
                    or not max(bare, shielded) <= bound
                    or not isclose(shielded - bare, point["environment_residual_ps"])):
                raise ValueError(f"{field}.loaded_line_check: the measured environment comparison is inconsistent")


@lru_cache
def process_evidence(name):
    """Read component-level evidence without promoting it to a fabric profile."""
    node = process_node(name, "process.node")
    resource = resource_path("data", "process_nodes", f"{node.name}.json")
    if not resource.is_file():
        return {}
    row = json.loads(resource.read_text())
    if (not isinstance(row, dict) or row.get("schema") != "noblewoods.process.evidence/1"
            or row.get("node") != node.name or row.get("openroad_platform") != node.openroad_platform):
        raise ValueError(f"process.node: {resource.name} does not describe {name} / {node.openroad_platform}")
    components = row.get("components")
    if not isinstance(components, dict) or any(
        not isinstance(value, dict) or not all(isinstance(value.get(key), str) and value[key]
                                               for key in ("status", "scope"))
        for value in components.values()
    ):
        raise ValueError(f"process.node: {resource.name} needs a status and scope for each component")
    validate_process_evidence(components)
    return components


def process_catalog():
    return {
        name: {"nominal_nm": node.nominal_nm, "technology": "predictive",
               "openroad_platform": node.openroad_platform,
               "fabric_profile": "available without local SRAM" if node.openram_technology is None else "available",
               "unavailable": [label for key, label in (
                   ("openram_technology", "bank-level SRAM cycle and power"),
                   ("cost_scenario_nm", "manufacturing cost and yield")) if getattr(node, key) is None],
               "components": process_evidence(name)}
        for name, node in _NODES.items()
    }
