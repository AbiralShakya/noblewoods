"""Physical endpoint wiring and resident-buffer transfers for serving graphs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from typing import Mapping, Sequence

from noblewoods.backends.builtin import Fields
from noblewoods.dram_timing import is_dram_attachment, memory_access_directions
from noblewoods.evaluate import (
    BITS_PER_BYTE, DEFAULT_INCLUDE_LATENCY, HZ_PER_GHZ, NS, PJ, Report, _level_access_energy_pj, read_host_share, with_staging,
)
from noblewoods.fabric_routes import _characterize, _controller_policy
from noblewoods.mappers.base import LevelTraffic, level_by_name, link_path, transfer_times
from noblewoods.memory_completion import charge_paths, endpoint_completion, memory_paths
from noblewoods.spec import HardwareSpec
from silicon.links import area_from_width, inverter_width_um
from silicon.tech import load_tech


_ADAPTER_LAYER = "M7"   # Distinct from the M8 controller route and the M6 SRAM distribution tree.
_UM_PER_MM = 1e3
_ADAPTER_SOURCE = (
    "Design: one dedicated shared serving payload bus per named port on M7. "
    "Wire geometry follows the Nangate45 M7 LEF and FasterCap M7 field solution."
)


@dataclass(frozen=True)
class TransferLeg:
    seconds: float
    energy_j: float
    wire_bytes: float
    memory_completion: dict | None = None


@dataclass(frozen=True)
class EndpointRoute:
    name: str
    host: str
    layer: str
    bandwidth_bytes_per_s: float
    requested_bytes_per_s: float
    latency_s: float
    energy_pj_per_bit: float
    idle_w: float
    area_mm2: float
    available_cell_area_mm2: float
    track_area_mm2: float
    track_budget_mm2: float
    lane_count: int
    lane_rate_gbps: float
    lane_pitch_um: float
    corridor_width_mm: float
    corridor_budget_mm: float
    route_length_mm: float
    clock_ghz: float
    source: str
    assumptions: Mapping[str, str]

    def cost(self, payload_bytes: float, messages: int) -> TransferLeg:
        """Charge a serial adapter visit; standby is accounted per installed lane separately."""
        if not _positive(payload_bytes) or type(messages) is not int or messages < 1:
            raise ValueError(f"{self.name}: an endpoint transfer needs positive payload bytes and message count")
        return TransferLeg(
            seconds=payload_bytes / self.bandwidth_bytes_per_s + messages * self.latency_s,
            energy_j=payload_bytes * BITS_PER_BYTE * self.energy_pj_per_bit * PJ,
            wire_bytes=payload_bytes,
        )


def _positive(value) -> bool:
    return type(value) in (float, int) and isfinite(value) and value > 0


def _transport_host(hw: HardwareSpec, label: str) -> dict:
    fabric = hw.meta.get("fabric") or {}
    if fabric.get("wafer_stitch"):
        raise ValueError(f"pool {label}: serving transport for a stitched wafer needs an explicit gateway-to-region route")
    dies = [die for die in fabric.get("dies", ()) if die["role"] == "logic"]
    if len(dies) != 1 or "placement_budget" not in dies[0]:
        raise ValueError(f"pool {label}: serving transport needs one physically budgeted logic die per rank")
    return dies[0]


def compile_transport_routes(
    hw: HardwareSpec, label: str, ports: Mapping[str, Mapping[str, float]],
) -> dict[str, EndpointRoute]:
    """Install all named internal adapters on a separate, bounded metal plane per host rank.

    Each rank's port adapter is sized to carry the whole named external port rate.
    The external fabric remains one shared channel, without an inferred rank multiplier.
    Installing multiple ports reserves their cell, track-area and corridor budgets together.
    """
    die = _transport_host(hw, label)
    design = _controller_policy()
    technology, layer = design["technology"], _ADAPTER_LAYER
    tech = load_tech(technology)
    if hw.tech != technology:
        raise ValueError(f"pool {label}: serving transport has a geometry model for {technology}, got {hw.tech!r}")
    occupied = {design["layer"], tech.roles["semi_global"]}
    occupied.update(link.derived_from.get("layer") for link in hw.links.values() if link.derived_from)
    if layer in occupied:
        raise ValueError(f"pool {label}: transport metal plane {layer} is already assigned to an existing link")
    if layer not in tech.metal:
        raise ValueError(f"pool {label}: transport metal plane {layer} is not characterized by {technology}")
    matrix = [unit for unit in hw.compute if unit.kind in {"systolic", "tensor_core"}]
    clock = min((unit.freq_ghz for unit in matrix), default=float())
    if not _positive(clock):
        raise ValueError(f"pool {label}: serving transport needs a characterized bank-interface clock")
    side = sqrt(die["area_mm2"])
    fraction = design["maximum_track_share"]
    track_budget = die["area_mm2"] * fraction
    corridor_budget = side * fraction
    available_cell_area = die["area_mm2"] - die["placement_budget"]["die_used_mm2"]
    assumptions = {
        "metal_plane": "M7 carries these adapters separately from the existing controller and SRAM banks.",
        "track_share": design["assumptions"]["maximum_track_share"],
        "routing": "The normal route extends from the port to the bank collection point at half the square-die side. "
                   "A supplied path is bounded by the die diagonal. The allocation limits total tracks and area, "
                   "pending a detailed routed floorplan and obstruction map.",
        "clock": "On-die transport moves parallel words at the slowest active matrix clock. SerDes conversions "
                 "and package propagation are priced in the external attachment.",
        "area": "Install driver, repeaters, receiver and two boundary registers for each direction. "
                "The half-duplex interface shares conductors, and only the active direction switches. "
                "Controller RTL packing, direction control and clock distribution require further characterization.",
    }
    receiver = area_from_width(tech, inverter_width_um(tech, tech.circuit("full_swing")["rx_mult"]))
    registers = len(("launch", "capture")) * tech.circuit("boundary_ff")["area_um2"]
    directions = len(("send", "receive"))
    routes = {}
    for name, port in ports.items():
        if set(port) - {"bandwidth_bytes_per_s", "route_length_mm"} or "bandwidth_bytes_per_s" not in port:
            raise ValueError(f"pool {label}, link {name}: state the adapter's bandwidth and optional route length")
        bandwidth = port["bandwidth_bytes_per_s"]
        length = port.get("route_length_mm", side / 2)
        if not _positive(bandwidth) or not _positive(length) or length > sqrt(2) * side:
            raise ValueError(f"pool {label}, link {name}: need positive bandwidth and a route within "
                             f"the {sqrt(2) * side:g} mm die diagonal")
        lane, circuit = _characterize(technology, length, clock, layer)
        if not _positive(lane.lane_rate_gbps) or not _positive(lane.wires_per_bit):
            raise ValueError(f"pool {label}, link {name}: characterization produced no feasible lane rate")
        one_lane_rate = lane.lane_rate_gbps * HZ_PER_GHZ / (BITS_PER_BYTE * lane.wires_per_bit)
        lanes = ceil(bandwidth / one_lane_rate)
        routes[name] = EndpointRoute(
            name=name, host=die["name"], layer=layer, bandwidth_bytes_per_s=lanes * one_lane_rate,
            requested_bytes_per_s=bandwidth, latency_s=lane.latency_ns * NS,

            energy_pj_per_bit=lane.energy_pj_per_bit, idle_w=directions * lanes * lane.leakage_w_per_lane,
            area_mm2=directions * lanes * (circuit.cell_area_um2 + receiver + registers) / _UM_PER_MM**2,
            available_cell_area_mm2=available_cell_area,
            track_area_mm2=lanes * lane.lane_area_um2 / _UM_PER_MM**2, track_budget_mm2=track_budget,
            lane_count=lanes, lane_rate_gbps=lane.lane_rate_gbps, lane_pitch_um=lane.lane_pitch_um,
            corridor_width_mm=lanes * lane.lane_pitch_um / _UM_PER_MM, corridor_budget_mm=corridor_budget,
            route_length_mm=length, clock_ghz=clock, source=f"{_ADAPTER_SOURCE} {lane.source}",
            assumptions=assumptions,
        )
    for field, budget, budget_label, unit in (
        ("track_area_mm2", track_budget, f"{layer} track area", "mm²"),
        ("corridor_width_mm", corridor_budget, f"{layer} corridor width", "mm"),
        ("area_mm2", available_cell_area, "endpoint cell area", "mm²"),
    ):
        used = sum(getattr(route, field) for route in routes.values())
        if used > budget:
            raise ValueError(f"pool {label}: link adapters {', '.join(routes)} need {used:g} {unit} of "
                             f"{budget_label}, only {budget:g} {unit} available")
    return routes


@dataclass(frozen=True)
class BufferCopy:
    """One materialized tensor extent and its concrete unicast multiplicity."""

    tensor: str
    bytes_per_copy: float
    copies: int
    max_copies_per_rank: int


def price_resident_copy(
    hw: HardwareSpec, report: Report, copies: Sequence[BufferCopy], *, writes: bool, label: str,
) -> TransferLeg:
    """Price verified resident buffer traffic through its actual tiers and links.

    Each copy keeps its own page and burst boundaries. For time, sum service per
    tier and link on the busiest rank. Independent paths can overlap; shared
    paths see all their copies.
    Each descriptor should name a separate logical buffer in this transfer; call
    once per chronological boundary when different applications reuse its name.
    """
    by_name = {record.tensor: record for record in report.residency if not record.is_transient}
    backend = Fields()
    byte_count, energy_pj = float(), float()
    seen, path_times = set(), defaultdict(float)
    resident = defaultdict(dict)
    enabled = report.options.get("include_latency", DEFAULT_INCLUDE_LATENCY)
    for copy in copies:
        record = by_name.get(copy.tensor)
        if record is None:
            raise ValueError(f"{label}: transfer tensor {copy.tensor!r} has no materialized tier residence")
        if not _positive(copy.bytes_per_copy) or copy.bytes_per_copy > record.bytes:
            raise ValueError(f"{label}: {copy.tensor!r} transfer needs {copy.bytes_per_copy:g} B per copy, "
                             f"only {record.bytes:g} B materialized per rank")
        if (type(copy.copies) is not int or type(copy.max_copies_per_rank) is not int
                or not 0 < copy.max_copies_per_rank <= copy.copies):
            raise ValueError(f"{label}: invalid copy multiplicity for {copy.tensor!r}")
        if writes and copy.max_copies_per_rank * copy.bytes_per_copy > record.bytes:
            raise ValueError(f"{label}: writes of {copy.tensor!r} need "
                             f"{copy.max_copies_per_rank * copy.bytes_per_copy:g} B per rank, "
                             f"only {record.bytes:g} B reserved")
        if copy.tensor in seen:
            raise ValueError(f"{label}: repeated buffer {copy.tensor!r}; specify its copy multiplicity once")
        seen.add(copy.tensor)
        traffic = (LevelTraffic(write_bytes=copy.bytes_per_copy) if writes else
                   LevelTraffic(read_bytes=copy.bytes_per_copy))
        staged = with_staging(hw, {record.level: {copy.tensor: traffic}})
        for resource, seconds in transfer_times(hw, staged, 1.0, backend).items():
            path_times[resource] += copy.max_copies_per_rank * seconds
        resident[record.level][copy.tensor] = (
            LevelTraffic(write_bytes=copy.max_copies_per_rank * copy.bytes_per_copy) if writes else
            LevelTraffic(read_bytes=copy.max_copies_per_rank * copy.bytes_per_copy))
        byte_count += copy.bytes_per_copy * copy.copies
        for tier, charged in staged.items():
            level = level_by_name(hw, tier)
            for t, (useful, dq) in zip(charged.values(), memory_access_directions(level, charged.values())):
                fraction = t.read_bytes / t.bytes
                value = _level_access_energy_pj(backend, level, t, fraction, dq_bytes=dq)
                if value is None:
                    raise ValueError(f"{label}: transfer tier {tier!r} has no incremental access energy")
                energy_pj += copy.copies * value
                for pos, key in enumerate(link_path(level)):
                    link = hw.link(key)
                    if link.energy_pj_per_bit is None or link.bandwidth_bytes_per_s <= 0:
                        raise ValueError(f"{label}: transfer link {key!r} has no finite energy or rate")
                    carried = dq if is_dram_attachment(level, pos) else useful
                    read_bytes = carried.read_bytes
                    if not pos and level.drives_link and read_bytes:
                        share = read_host_share(link)
                        if share is None:
                            raise ValueError(f"{label}: transfer link {key!r} has no separate host read-energy share")
                        read_bytes *= share
                    bits = BITS_PER_BYTE * (carried.write_bytes + read_bytes)
                    energy_pj += copy.copies * bits * link.energy_pj_per_bit
    # One set of paths per rank's whole transfer. Each tier and link drains at
    # the service charged for all of its copies and tensors.
    paths = (charge_paths(memory_paths(hw, with_staging(hw, dict(resident)), backend), path_times)
             if enabled and resident else ())
    seconds, latency = endpoint_completion(paths, path_times, enabled=enabled)
    return TransferLeg(seconds=seconds, energy_j=energy_pj * PJ, wire_bytes=byte_count, memory_completion=latency)
