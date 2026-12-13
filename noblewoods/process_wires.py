"""Evaluate registered on-die spans from the owning process's routed evidence."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, isfinite

from noblewoods.process_nodes import process_evidence, registered_wire_process


@dataclass(frozen=True)
class Metal:
    width_um: float
    pitch_um: float
    resistance_ohm_per_um: float
    capacitance_ff_per_mm: float
    vias_ohm: tuple


@dataclass(frozen=True)
class RoutingStack:
    name: str
    roles: dict
    metal: dict

    def layer(self, name):
        if name not in self.metal:
            raise ValueError(f"route.layer: {self.name} supports {', '.join(self.metal)}, got {name!r}")
        return self.metal[name]


@lru_cache
def routing_stack(technology):
    from silicon.tech import load_tech

    process = registered_wire_process(technology)
    if process is None:
        return load_tech(technology)
    metal = {}
    for point in process_evidence(process.name)["upper_metal_wires"]["points"]:
        g = point["geometry"]
        adjacent = 2 * point["c_adjacent_ff_per_mm_per_neighbor"]
        layer = Metal(g["width_um"], g["width_um"] + g["spacing_um"], g["r_ohm_per_um"],
                      point["c_ground_ff_per_mm"] + 2 * adjacent,
                      tuple(g["adjacent_via_ohm"]))
        if g["layer"] not in metal or layer.pitch_um < metal[g["layer"]].pitch_um:
            metal[g["layer"]] = layer
    return RoutingStack(technology, process.routing_roles, metal)


def endpoint_area(technology, *, repeater_area_um2=float()):
    from silicon.links import area_from_width, inverter_width_um

    tech = routing_stack(technology)
    if isinstance(tech, RoutingStack):
        # Covered within the full routed bank charged by characterize_registered_link.
        return repeater_area_um2
    return (repeater_area_um2 + area_from_width(tech, inverter_width_um(tech, tech.circuit("full_swing")["rx_mult"]))
            + 2 * tech.circuit("boundary_ff")["area_um2"])


def characterize_registered_link(name, technology, kind, params):
    from types import SimpleNamespace
    from noblewoods.spec import LinkModel

    if kind != "wire_2d":
        raise ValueError(f"links.{name}.derive.kind: {technology} covers registered on-die wires; "
                         "this attachment needs its own endpoint characterization")
    optional = {"layer", "clock_ghz", "length_mm", "activity", "include_boundary_ff", "lanes", "source"}
    if params.keys() - optional or params.get("include_boundary_ff", True) is not True:
        raise ValueError(f"links.{name}.derive: the registered wire model requires its routed boundaries")
    process = registered_wire_process(technology)
    evidence = process_evidence(process.name)
    bank = evidence["parallel_lane"]
    operating = bank["operating_point"]
    probe = evidence["upper_metal_wires"]["loaded_line_check"]
    stack = routing_stack(technology)
    layer = params.get("layer", stack.roles["global"])
    metal = stack.layer(layer)
    max_span_mm = max(row["length_um"] for row in probe["points"]) / 1000
    length = params.get("length_mm")
    clock = params.get("clock_ghz", operating["clock_ghz"])
    activity = params.get("activity", bank["default_toggle_probability"])
    if any(type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in (length, clock)):
        raise ValueError(f"links.{name}.derive: positive finite length_mm and clock_ghz are required")
    if clock > operating["clock_ghz"]:
        raise ValueError(f"links.{name}.derive.clock_ghz: exceeds the routed endpoint's "
                         f"{operating['clock_ghz']:g} GHz clock")
    if type(activity) not in (int, float) or not 0 <= activity <= 1:
        raise ValueError(f"links.{name}.derive.activity: expected a toggle probability in [0, 1]")
    span_ratio = length / max_span_mm
    if not isfinite(span_ratio):
        raise ValueError(f"links.{name}.derive.length_mm: route span count is outside the model")
    span_count = ceil(span_ratio)
    length_per_span = length / span_count
    capacitance = length_per_span * metal.capacitance_ff_per_mm
    resistance = length_per_span * 1000 * metal.resistance_ohm_per_um
    entry, output = metal.vias_ohm
    load = probe["receiver_ff"]
    moment = ((probe["driver_ohm"] + entry) * (capacitance + load)
              + resistance * (capacitance / 2 + load) + output * load)
    # The characterized local clock slot covers the endpoints. The extra load is a conservative
    # extension of that circuit, priced with both adjacent wires switching the opposite way.
    placed_period_ns = 1 / operating["clock_ghz"]
    period_ns = placed_period_ns + 2 * moment / 1e6
    slots = ceil(clock * period_ns)
    rate = clock / slots
    samples = {row["pattern"]: row for row in bank["activity"]}
    fixed = samples["held"]["dynamic_pj_per_clock_bit"] * slots * span_count
    switching = span_count * (max(row["incremental_pj_per_transition"]
                                 for pattern, row in samples.items() if pattern != "held")
                             + capacitance * operating["voltage_v"]**2 / (2 * 1000))
    leakage = span_count * max(row["leakage_w"] for row in samples.values()) / operating["lanes"]
    area = span_count * bank["route"]["core_um2"] / operating["lanes"]
    source = f"Registered {process.logic_library} bank and {layer} loaded RC bound. " + params.get("source", "")
    payload = LinkModel(name=name, kind=kind, activity=activity, lane_rate_gbps=rate,
                        lane_pitch_um=metal.pitch_um, lane_area_um2=length * 1000 * metal.pitch_um,
                        wires_per_bit=len(("payload",)), latency_ns=span_count * slots / clock, lanes=params.get("lanes", int()),
                        energy_pj_per_bit=fixed + activity * switching, fixed_pj_per_bit=fixed,
                        switching_pj_per_toggle=switching, leakage_w_per_lane=leakage,
                        vdd=operating["voltage_v"], source=source,
                        derived_from={"kind": kind, "tech": technology, "layer": layer, "length_mm": length,
                                      "span_count": span_count, "span_length_mm": length_per_span,
                                      "span_resistance_ohm": resistance, "span_capacitance_ff": capacitance,
                                      "span_budget_ns": period_ns, "clock_slots_per_span": slots},
                        assumptions={"scope": "Nominal registered spans with opposite-switch wire load. "
                                     "Register placement and independent clock corners require physical signoff."})
    return payload, SimpleNamespace(cell_area_um2=area, link_rate_gbps=1 / period_ns, notes=(source,))
