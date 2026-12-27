"""Physical width and wire costs for a first-order, bank-striped on-die bus."""

from __future__ import annotations

from functools import lru_cache
from math import ceil, floor, hypot, isfinite, sqrt

from vlsr.presets import HW_DIR
from vlsr.spec import load_yaml
from silicon.links import characterize_link_detailed
from vlsr.process_wires import endpoint_area, routing_stack


# Track pitches of the layers that can run from the controllers into the die (accuracy.bus_cross_section): NanGate45 M8 and M10, tech LEF;
# ASAP7 M9 drawn 0.16 um wide with 0.16 um spaces, the widest wire whose resistance the 7 nm bus study solved.
CROSS_SECTION_UM = {"m8": (0.8,), "m8_m10": (0.8, 1.6), "asap7_m9": (0.32,)}


@lru_cache
def _controller_policy(technology=None):
    policy = load_yaml(HW_DIR.parent / "fabric" / "routes.yaml")["controller"]
    if technology is None or technology == policy["technology"]:
        return policy
    tech = routing_stack(technology)
    return {**policy, "technology": technology, "layer": tech.roles["global"],
            "source": f"Design: one striped controller-to-bank bus on the {tech.name} global routing layer."}


@lru_cache
def _characterize(technology, length_mm, clock_ghz, layer, *, placed=False):
    return characterize_link_detailed("controller_lane", technology, "wire_2d", length_mm=length_mm,
                                      clock_ghz=clock_ghz, layer=layer, include_boundary_ff=True, compact_sizing=placed)


def controller_route(name, area_mm2, banks, clock_ghz, requested_bytes_per_s, route_length_mm=None,
                     *, technology=None, cross_section=None, side_mm=None, edge_mm=None):
    """Size lanes against per-bank and aggregate track budgets, then price the same physical route.

    ``side_mm``: the side the controllers sit on, where the die is no square. ``edge_mm``: the mm of edge the bus starts along, one number a side (vlsr/bus_edge.py); the budgets
    inside the die are then those of the cross-section's own metals and as many tracks sideways."""
    if (type(banks) is not int or banks < 1 or not all(
            isfinite(x) and x > 0 for x in (area_mm2, clock_ghz, requested_bytes_per_s))):
        raise ValueError(f"{name}: give positive die area, controller clock, bank count and payload rate")
    side_mm = side_mm or sqrt(area_mm2)
    length_mm = side_mm / 2 if route_length_mm is None else route_length_mm
    if not isfinite(length_mm) or not 0 < length_mm <= hypot(side_mm, area_mm2 / side_mm) * (1 + 1e-12):
        raise ValueError(f"{name}: route must be longer than zero and within the {hypot(side_mm, area_mm2 / side_mm):g} mm die diagonal")
    policy = _controller_policy(technology)
    lane, circuit = _characterize(policy["technology"], length_mm, clock_ghz, policy["layer"])
    area_per_lane_um2 = endpoint_area(policy["technology"], repeater_area_um2=circuit.cell_area_um2)
    metal_track_area_per_lane_mm2 = lane.lane_area_um2 / 1e6
    lane_bytes_per_s = lane.lane_rate_gbps * 1e9 / (8 * lane.wires_per_bit)
    corridor_width_um = sqrt(area_mm2 / banks) * 1e3 * policy["maximum_track_share"]
    corridor_lanes = floor(corridor_width_um / lane.lane_pitch_um)
    metal_plane_lanes = floor(area_mm2 * policy["maximum_track_share"] / metal_track_area_per_lane_mm2)
    if cross_section:
        # Every lane leaves the controllers through one die side. Lanes on the other layers are priced as this layer's.
        pitches = CROSS_SECTION_UM[cross_section]
        if edge_mm:
            tracks = sum(1e3 / pitch for pitch in pitches)                               # a mm, up; the pair below has as many sideways at both nodes
            corridor_lanes = floor(sqrt(area_mm2 / banks) * tracks * policy["maximum_track_share"])
            metal_plane_lanes = floor(area_mm2 * 2 * tracks * policy["maximum_track_share"] / length_mm)
        crossing = sum(floor(mm * 1e3 * policy["maximum_track_share"] / pitch) for mm in edge_mm or (side_mm,) for pitch in pitches)
        corridor_lanes = min(corridor_lanes, crossing // banks)
    lanes_per_bank = min(ceil(requested_bytes_per_s / (banks * lane_bytes_per_s)),
                         corridor_lanes, metal_plane_lanes // banks)
    if lanes_per_bank < 1:
        raise ValueError(f"{name}: the die track budget cannot route one payload lane to each of {banks} banks")
    lanes = banks * lanes_per_bank
    assumptions = {
        **policy["assumptions"],
        "routing": ("One direct shared bus, striped evenly across bank corridors, with a half-die default route. "
                    "Traffic must be bank-balanced to use the total lane rate. A placed floorplan is needed "
                    "to confirm pin access, crossovers and controller fanout."),
        "area_mm2": ("Repeater, receiver and launch/capture register area are priced. Controller arbitration, "
                     "queues and clock distribution need controller RTL area or a routed netlist."),
    }
    config = {
        "derive": {"kind": "wire_2d", "layer": policy["layer"], "length_mm": length_mm,
                   "clock_ghz": clock_ghz, "include_boundary_ff": True},
        "lanes": lanes,
        "shared_directions": True,
        "source": policy["source"],
        "assumptions": assumptions,
    }
    provenance = {
        "capacity_bytes_per_s": lanes * lane_bytes_per_s,
        "requested_bytes_per_s": requested_bytes_per_s,
        "routing_capacity_bytes_per_s": banks * min(corridor_lanes, metal_plane_lanes // banks) * lane_bytes_per_s,
        "area_mm2": lanes * area_per_lane_um2 / 1e6,
        "track_area_mm2": lanes * metal_track_area_per_lane_mm2,
        "track_budget_mm2": area_mm2 * policy["maximum_track_share"],
        "route_length_mm": length_mm,
        **({"edge_mm": list(edge_mm)} if edge_mm else {}),
        "lane_count": lanes, "lanes_per_bank": lanes_per_bank, "clock_ghz": clock_ghz,
        "lane_rate_gbps": lane.lane_rate_gbps, "lane_pitch_um": lane.lane_pitch_um,
        "energy_pj_per_bit": lane.energy_pj_per_bit, "idle_w": lanes * lane.leakage_w_per_lane,
        "latency_ns": lane.latency_ns, "source": f"{policy['source']} {lane.source}",
        "assumptions": assumptions, "sizing_notes": circuit.notes,
    }
    return config, provenance
