"""Physical endpoint wiring and resident-buffer transfers for serving graphs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from math import ceil, isclose, isfinite, sqrt
from typing import Mapping, Sequence

from noblewoods.clock_domains import (ASYNC_FIFO, Bridge, adapter_handoffs, bridge_clock_factor, bridge_component,
                                      charges as clock_charges, clock_side,
                                      handoff_evidence, handoffs,
                                      power_basis, service_basis)
from noblewoods.backends.builtin import Fields
from noblewoods.dram_timing import (
    controller_energy_pj, request_packet_energy_gaps, is_dram_attachment, memory_access_directions,
    request_link_bytes,
)
from noblewoods.evaluate import (
    BITS_PER_BYTE, DEFAULT_INCLUDE_LATENCY, HZ_PER_GHZ, NS, PJ, Report, _DEFAULT_SENSITIVITY_REL, _level_access_energy_pj,
    _link_access_energy_pj, _unit_clock_power, with_staging,
)
from noblewoods.fabric_routes import _characterize, _controller_policy
from noblewoods.hardware_coverage import scale
from noblewoods.mappers.base import LevelTraffic, level_by_name, link_path, serial_payload, transfer_times
from noblewoods.marginal_trace import accurate_total as fsum
from noblewoods.marginal_trace import maximum
from noblewoods.memory_completion import charge_paths, endpoint_completion, memory_paths
from noblewoods.process_nodes import process_node
from noblewoods.spec import HardwareSpec
from noblewoods.process_wires import endpoint_area, routing_stack


_UM_PER_MM = 1e3
_SERVING_DIRECTIONS = ("send", "receive")
_ADAPTER_SOURCE = (
    "Design: one dedicated shared serving payload bus per named port on M7. "
    "Wire geometry follows the Nangate45 M7 LEF and FasterCap M7 field solution."
)


@dataclass(frozen=True)
class ClockVisit:
    words: int
    seconds_per_call: float
    dynamic_j_per_call: float


@dataclass(frozen=True)
class TransferLeg:
    seconds: float
    energy_j: float | None
    wire_bytes: float
    memory_completion: dict | None = None
    missing_energy: tuple[str, ...] = ()

    peak_rank_energy_j: float | None = None
    clock_visits: tuple[ClockVisit, ...] = ()
    messages: int = 0
    message_sizes: tuple[float, ...] = ()
    receive: bool = False
    pacing_floor_s: float = 0.0
    stream_s: tuple[float, ...] = ()
    stream_j: tuple[float, ...] = ()


def adapter_standby(hw, adapter, options):
    """Standby already represented in a placed report is charged only once."""
    if "serving_adapter_idle_w" in hw.meta or "static_power" in options.get("exclude_terms", ()):
        return 0.0
    return adapter.idle_w


def adapter_handoff_model(seconds, energy, endpoints, *, occupied_s, pipeline_time=None, visit_standby_energy=None):
    """Report priced converter visits and perturb their coefficients for one call."""
    visits = [(bridge, visit, bool(idle)) for adapter, leg, idle in endpoints.values()
              for bridge, visit in zip(adapter.handoffs, leg.clock_visits, strict=True)]
    if not visits:
        return {}
    seconds = float(seconds)
    energy = float(energy) if energy is not None else None
    idle_w = sum(idle for _, _, idle in endpoints.values())
    rows = []
    styles = tuple(dict.fromkeys(bridge.style for bridge, _, _ in visits))
    terms = [
        (name if len(styles) == 1 else f"{style}.{name}", service, power,
         {id(bridge) for bridge, _, _ in visits if bridge.style == style}, basis)
        for style in styles
        for name, service, power, basis in (
            ("word_service", True, False, service_basis(style)),
            ("power", False, True, power_basis(style)),
        )
    ]
    terms.append(("width_extrapolation", True, True,
                  {id(bridge) for bridge, _, _ in visits if bridge.width_extrapolated},
                  "Affine cell cost and modeled word service at widths beyond the measured envelope."))
    for name, service, power, selected, basis in terms:
        if not selected:
            continue
        switch_j = sum(visit.dynamic_j_per_call for bridge, visit, _ in visits if id(bridge) in selected)
        standby_w = fsum(bridge.leakage_w + bridge.idle_clock_w
                         for bridge, _, _ in visits if id(bridge) in selected)
        charged_w = fsum(bridge.leakage_w + bridge.idle_clock_w
                         for bridge, _, charged in visits if charged and id(bridge) in selected)
        changes = {}
        for arm, relative in (("lower", -_DEFAULT_SENSITIVITY_REL), ("upper", _DEFAULT_SENSITIVITY_REL)):
            extra_s = extra_standby_j = 0.0
            if service:
                trial_legs = []
                for adapter, leg, _ in endpoints.values():
                    factors = tuple(1 + relative if id(bridge) in selected else 1.0 for bridge in adapter.handoffs)
                    trial = adapter.cost(leg.wire_bytes, leg.messages, message_sizes=leg.message_sizes,
                                         receive=leg.receive, service_factors=factors)
                    trial_legs.append(pace_adapter(trial, leg.pacing_floor_s))
                original_legs = tuple(leg for _, leg, _ in endpoints.values())
                if pipeline_time:
                    extra_s = pipeline_time(*trial_legs) - pipeline_time(*original_legs)
                else:
                    extra_s = sum(trial.seconds - leg.seconds for trial, leg in zip(trial_legs, original_legs, strict=True))
                if visit_standby_energy is not None:
                    extra_standby_j = visit_standby_energy(*trial_legs) - visit_standby_energy(*original_legs)
            extra_j = extra_s * idle_w + extra_standby_j
            if power:
                extra_j += relative * (switch_j + charged_w * (occupied_s + extra_s))
            changes[arm] = {"input_change_fraction": relative, "seconds_per_call_change_fraction": extra_s / seconds,
                            "energy_j_per_call_change_fraction": extra_j / energy if energy else None,
                            "installed_standby_w_change": relative * standby_w if power else float()}
        rows.append({"path": f"adapter_clock_handoff.{name}", "kind": "default_assumption",
                     "source_class": "local_characterization", "basis": basis, "sensitivity": changes})
    return {
        "scope": "One transfer call at fixed clocks, wire and buffer service, and power pacing. "
                 "Population results use the representative cohort's call. Installed standby changes "
                 "are shown separately when the pool already pays them.",
        "visits": {side: [{**handoff_evidence(bridge), "endpoints": bridge.endpoints, **asdict(visit)}
                          for bridge, visit in zip(adapter.handoffs, leg.clock_visits, strict=True)]
                   for side, (adapter, leg, _) in endpoints.items()},
        "default_assumptions": rows,
    }


def copy_seconds(hw, report, seconds, peak_rank_energy_j, label, *, additional_idle_w=float(), board_limit_w=None):
    """Pace each serial copy visit to the residual electrical budget on its busiest rank."""
    from noblewoods.evaluate import _REL_TOL

    limit = report.power_limit_w if board_limit_w is None else board_limit_w
    if (not hw.meta.get("fabric", {}).get("floorplan") or limit is None
            or not report.feasible or not peak_rank_energy_j):
        return seconds
    standby = standby_board_bound_w(report)
    if standby is None:
        return seconds
    if spare_board_bound_w(report) + additional_idle_w > limit * (1 + _REL_TOL):
        raise ValueError(f"{label}: spare board standby exceeds the {limit:g} W per-chip limit")
    available = limit - standby - additional_idle_w
    if available <= 0:
        raise ValueError(f"{label}: no power remains for copy activity under the "
                         f"{limit:g} W per-chip limit")
    return maximum(seconds, peak_rank_energy_j / available)


def wire_occupancy(path, payload_bytes, *, drain=True):
    """Price one message through channel release or final frame arrival."""
    from noblewoods.ethernet import serialization_seconds

    return serialization_seconds(payload_bytes, path["bandwidth_bytes_per_s"], path.get("ethernet"),
                                 drain=drain, endpoint_rate=path.get("endpoint_bytes_per_s"))


def idle_board_watts(report):
    """Return the installed rank's modeled standby and clock power at this operating point."""
    if report.metric_coverage.get("idle_power"):
        return None
    return sum(j for name, j in (report.energy_by_component or {}).items()
               if name.partition(":")[0] in ("clock", "static")) / report.step_time_s


def standby_board_bound_w(report):
    """Bound standby on the mapped boards that can perform the visit."""
    average = idle_board_watts(report)
    if average is None:
        return None
    thermal = getattr(report, "thermal_detail", {})
    return max(average, thermal.get("max_active_static_w", 0.0))


def spare_board_bound_w(report):
    """Check powered boards that have no mapped copy activity."""
    thermal = getattr(report, "thermal_detail", {})
    receipt = thermal.get("installed_idle", {})
    ranks = receipt.get("idle_rank_slots", 0)
    average = receipt["power_w"] / ranks if ranks else 0.0
    return max(average, thermal.get("max_idle_static_w", 0.0))


def busiest_standby_report(reports):
    def demand(report):
        watts = standby_board_bound_w(report)
        return float("inf") if watts is None else watts

    return max(reports, key=demand)


def replica_copy_standby_watts(hw, reports, options, *, include_adapters=False):
    """Sum held-replica compute clocks and board standby across installed ranks."""
    active_ranks = sum(report.chips for report in reports)
    clocks_w = standby_w = 0.0
    for report in reports:
        rank_rate = report.chips / report.step_time_s
        for term, joules in (report.energy_by_component or {}).items():
            if term.startswith("clock:"):
                clocks_w += joules * rank_rate
            elif term.startswith("static") and (include_adapters or not term.startswith("static:serving_adapter:")):
                standby_w += joules * rank_rate
    if any(report.metric_coverage.get("idle_power") for report in reports):
        standby_w = None
    if (spare := hw.system.chips - active_ranks) > 0:
        logic, memory = map(max, zip(*(copy_clock_factors(report) for report in reports), strict=True))
        thermal = getattr(reports[0], "thermal_detail", {}) if len(reports) == 1 else {}
        receipt = thermal.get("installed_idle", {})
        if "installed_idle_power_w" in thermal:
            installed_w = thermal["installed_idle_power_w"]
        elif receipt.get("idle_rank_slots") == spare:
            installed_w = receipt["power_w"]
        else:
            installed_w = scale(installed_idle_board_watts(hw, options, clock_factor=logic, memory_factor=memory), spare)
        occupancy = thermal.get("package_occupancy", ())
        if occupancy and all("idle_bank_clock_w_per_package" in row for row in occupancy):
            spare_clock_w = fsum(row["packages"] * row["idle_bank_clock_w_per_package"] for row in occupancy)
        else:
            spare_clock_w = spare * logic * (fsum(hw.meta.get("compute_powered_idle_w", {}).values())
                                             + fsum(_unit_clock_power(hw).values()))
        clocks_w += spare_clock_w
        if installed_w is None:
            standby_w = None
        elif standby_w is not None:
            adapters_w = (0.0 if include_adapters or "static_power" in options["exclude_terms"] else
                          receipt.get("adapter_power_w", spare * fsum(hw.meta.get("serving_adapter_idle_w", {}).values())))
            standby_w += installed_w - spare_clock_w - adapters_w
    return clocks_w, standby_w


def installed_idle_board_watts(hw, options, *, clock_factor=1.0, memory_factor=1.0):
    """Price an unoccupied rank at its declared temperature or static reference."""
    from noblewoods.derivations.clock_tree import charged_members
    from noblewoods.evaluate import _board_static_power
    from noblewoods.hardware_coverage import coverage

    wafer = None
    if hw.meta.get("fabric", {}).get("wafer_stitch"):
        from noblewoods.wafer import WaferTraffic

        wafer = WaferTraffic(hw)
    use_static = "static_power" not in options["exclude_terms"]
    if coverage(hw, (), include_idle=use_static).get("idle_power"):
        return None
    _, _, static, _, _, _ = _board_static_power(hw, wafer, use_static, [])
    tree = charged_members(hw) if use_static and options.get("clock_distribution") == "charged" else ()
    def rate(member):
        return clock_factor if clock_side(hw, member, "memory") == "logic" else memory_factor

    tree_w = fsum(row["dynamic_w"] * rate(row["member"]) + row["leakage_w"] for row in tree)
    declared_w = fsum(_unit_clock_power(hw).values()) * clock_factor
    bank_delta = (clock_factor - 1.0) * fsum(hw.meta.get("compute_powered_idle_w", {}).values())
    switch_delta = 0.0
    if use_static:
        switch_delta = fsum(
            bridge.idle_clock_w * (bridge_clock_factor(hw, bridge, clock_factor, memory_factor) - 1.0)
            for bridge in hw.meta.get("_clock_bridges", {}).values()
        ) + fsum(watts * (rate(f"link:{name}") - 1.0)
                 for name, watts in hw.meta.get("controller_clock_power_w", {}).items())
    return static + tree_w + declared_w + bank_delta + switch_delta


def wire_power(path, costs=None):
    """Bound wire watts without a known message size."""
    from noblewoods.range_transport import message_hold_s

    payload_w = path["bandwidth_bytes_per_s"] * BITS_PER_BYTE * path["energy_pj_per_bit"] * PJ
    event_j = (costs or {}).get(("serving_event", None), ("", 0.0))[1] * PJ
    if not event_j:
        return payload_w
    hold = message_hold_s(path, costs)
    # The message average weights payload and event energy by their respective hold intervals.
    return max(payload_w, event_j / hold) if hold else None


def message_wire_power(path, size):
    from noblewoods.range_transport import message_leg

    payload_w = wire_power(path)
    if ("serving_event", None) in path.get("range_costs", {}):
        message = message_leg(path, size, 1)
        return max(payload_w, message.dynamic_j / message.hold_s)
    return payload_w


@dataclass(frozen=True)
class TransportPower:
    """Conservative per-board electrical budget for an installed serving port."""

    limit_w: float
    scope: str
    adapter_idle_w: float
    concurrent_wire_w: Mapping[str, float]
    unchecked_wire: Mapping[str, str] = field(default_factory=dict)

    def overlap_reason(self, link):
        if reason := self.unchecked_wire.get(link):
            return f"links.{link}: overlapping wire power is unverified because {reason}"
        return None

    @property
    def reserve_w(self):
        return self.adapter_idle_w + fsum(self.concurrent_wire_w.values())

    def check(self, static_w, seconds, energy_j, label, *, memory_copy=False, wire=None):
        if static_w is None or energy_j is None:
            return None
        if memory_copy and self.scope == "kernel":
            return (f"{label}: serving refused because endpoint memory-copy service has no per-kernel power "
                    f"breakdown for the {self.limit_w:g} W board limit")
        return self._check_watts(static_w, energy_j / seconds if seconds else float(), label, wire)

    def check_wire(self, static_w, path, messages, label, *, wire):
        if static_w is None or path["energy_pj_per_bit"] is None:
            return None
        return self._check_watts(static_w, max(message_wire_power(path, size) for size in messages), label, wire)

    def check_stream(self, static_w, leg, path, label, *, wire):
        """Check coincident payload service at the priced adapter and board rates."""
        if static_w is None:
            return None
        if path["energy_pj_per_bit"] is None:
            return (f"{label}: serving refused because wire energy is unavailable for the "
                    f"{self.limit_w:g} W board limit")

        sizes = leg.message_sizes or (leg.wire_bytes,)
        peak_w = 0.0
        for size, seconds, joules in zip(sizes, leg.stream_s, leg.stream_j, strict=True):
            # The FIFO fill and board completion carry no payload switching.
            peak_w = max(peak_w, message_wire_power(path, size) + (joules / seconds if seconds else 0.0))
        return self._check_watts(static_w, peak_w, label, wire)

    def _check_watts(self, static_w, active_w, label, wire):
        from noblewoods.evaluate import _REL_TOL

        # This transfer replaces any concurrent reserve for its own shared channel.
        reserve = self.reserve_w - self.concurrent_wire_w.get(wire, 0.0)
        watts = static_w + reserve + active_w
        if watts > self.limit_w * (1 + _REL_TOL):
            return (f"{label}: serving refused because the {self.scope} power check requires up to "
                    f"{watts:.6g} W against the {self.limit_w:g} W board limit")
        return None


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
    handoffs: tuple[Bridge, ...] = ()

    @property
    def streams(self) -> bool:
        """Whether a FIFO handoff lets this adapter stream with the wire."""
        return bool(self.lane_count) and any(bridge.style == ASYNC_FIFO for bridge in self.handoffs)

    @property
    def effective_bandwidth_bytes_per_s(self):
        if not self.handoffs:
            return self.bandwidth_bytes_per_s
        wire_interval = 1 / self.bandwidth_bytes_per_s
        serial = 0.0
        for bridge in self.handoffs:
            interval = bridge.seconds() / (bridge.parallel_words * bridge.word_bytes)
            if bridge.style == ASYNC_FIFO:
                wire_interval = max(wire_interval, interval)
            else:
                serial += interval
        return 1 / (wire_interval + serial)

    def to_dict(self):
        result = asdict(self)
        if not self.handoffs:
            result.pop("handoffs")
        else:
            result["handoffs"] = [
                {**record, **handoff_evidence(bridge)}
                for record, bridge in zip(result["handoffs"], self.handoffs, strict=True)
            ]
            result["effective_bandwidth_bytes_per_s"] = self.effective_bandwidth_bytes_per_s
            wire = next((bridge for bridge in self.handoffs if bridge.endpoints[1].startswith("link:")), None)
            if wire:
                result["external_clock_ghz"] = wire.destination_ghz
        return result

    def cost(self, payload_bytes: float, messages: int, *, message_sizes=(), receive=False,
             service_factors=()) -> TransferLeg:
        """Charge serialization and first arrival at each dependent message boundary."""
        if not _positive(payload_bytes) or type(messages) is not int or messages < 1:
            raise ValueError(f"{self.name}: an endpoint transfer needs positive payload bytes and message count")
        if message_sizes and (len(message_sizes) != messages or not all(map(_positive, message_sizes))
                              or not isclose(fsum(message_sizes), payload_bytes)):
            raise ValueError(f"{self.name}: message sizes must match payload bytes and message count")
        sizes = tuple(message_sizes) or (payload_bytes,)
        wire = [size / self.bandwidth_bytes_per_s if self.lane_count else 0.0 for size in sizes]
        seconds = fsum(wire) + messages * self.latency_s if self.lane_count else 0.0
        energy = payload_bytes * BITS_PER_BYTE * self.energy_pj_per_bit * PJ
        streaming = any(bridge.style == ASYNC_FIFO for bridge in self.handoffs)
        stream_j = [size * BITS_PER_BYTE * self.energy_pj_per_bit * PJ for size in sizes] if streaming else []
        visits = []
        excess = []
        factors = service_factors or (1.0,) * len(self.handoffs)
        for bridge, factor in zip(self.handoffs, factors, strict=True):
            words = [ceil(size / bridge.word_bytes) for size in sizes]
            groups = [ceil(count / bridge.parallel_words) for count in words]
            if not message_sizes:
                words[0] += messages - 1
                groups[0] += messages - 1
            interval = factor * bridge.seconds()
            if bridge.style == ASYNC_FIFO:
                fill = factor * bridge.latency(reverse=receive)
                service = messages * fill
                # With no carrier, the first consumed group is already included in fill.
                stream = [max(0, group - (0 if self.lane_count else 1)) * interval for group in groups]
                excess.append([max(0.0, duration - carrier) for duration, carrier in zip(stream, wire)])
                for index, count in enumerate(words):
                    stream_j[index] += bridge.word_energy_j(count)
            else:
                service = sum(groups) * interval
                excess.append([0.0] * len(sizes))
            visit = ClockVisit(sum(words), service, bridge.word_energy_j(sum(words)))
            visits.append(visit)
            seconds += service
            energy += visit.dynamic_j_per_call
        for message, values in enumerate(zip(*excess)):
            binding = max(range(len(values)), key=values.__getitem__)
            charged = values[binding]
            visit = visits[binding]
            visits[binding] = replace(visit, seconds_per_call=visit.seconds_per_call + charged)
            seconds += charged
            wire[message] += charged
        return TransferLeg(seconds=seconds, energy_j=energy, wire_bytes=payload_bytes, clock_visits=tuple(visits),
                           messages=messages, message_sizes=tuple(message_sizes), receive=receive,
                           stream_s=tuple(wire) if streaming else (), stream_j=tuple(stream_j))


def pace_adapter(leg, floor):
    """Apply the fixed electrical pacing floor to adapter serialization."""
    added = max(0.0, floor - leg.seconds)
    if not added or not leg.stream_s:
        return replace(leg, seconds=leg.seconds + added, pacing_floor_s=floor)
    total = sum(leg.stream_s)
    stream = tuple(seconds + added * seconds / total for seconds in leg.stream_s)
    return replace(leg, seconds=leg.seconds + added, pacing_floor_s=floor, stream_s=stream)


def adapter_pipeline(wire_stream, source, target):
    """Combine concurrent per-message stream service and serial boundary delays."""
    if not source.stream_s and not target.stream_s:
        return sum(wire_stream), source.seconds + target.seconds
    streams = [wire_stream]
    startup = 0.0
    for endpoint in (source, target):
        if endpoint.stream_s:
            streams.append(endpoint.stream_s)
        startup += endpoint.seconds - sum(endpoint.stream_s)
    return sum(max(times) for times in zip(*streams, strict=True)), startup


def streamed_handoff(wire_stream, wire_hold_s, source, target):
    """Split one handoff into the shared stream and each endpoint's serial boundary delay.

    Each message occupies the shared stream for its slowest member, so the wire
    holds that span plus its non-stream overhead. An adapter keeps only the
    part of its service that is not stream, which runs before or after the wire.
    """
    hold, _ = adapter_pipeline(wire_stream, source, target)
    return (hold + wire_hold_s - sum(wire_stream),
            source.seconds - sum(source.stream_s), target.seconds - sum(target.stream_s))


def _positive(value) -> bool:
    return type(value) in (float, int) and isfinite(value) and value > 0


def _transport_host(hw: HardwareSpec, label: str) -> dict:
    fabric = hw.capabilities.installation or {}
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
    field = f"pools.{label}.hardware.dies.{die['name']}.node"
    process = process_node(die["node"], field)
    technology = process.require("wiring_technology", field)
    layer = process.require("serving_layer", field)
    design = _controller_policy(technology)
    tech = routing_stack(technology)
    occupied = {design["layer"], tech.roles["semi_global"]}
    occupied.update(link.derived_from.get("layer") for link in hw.links.values() if link.derived_from)
    floorplan = hw.meta.get("fabric", {}).get("floorplan")
    if not floorplan and layer in occupied:
        raise ValueError(f"pool {label}: transport metal plane {layer} is already assigned to an existing link")
    if layer not in tech.metal:
        raise ValueError(f"pool {label}: transport metal plane {layer} is not characterized by {technology}")
    matrix = [unit for unit in hw.compute if unit.kind in {"systolic", "tensor_core"}]
    clock = min((unit.freq_ghz for unit in matrix), default=float())
    if not _positive(clock):
        raise ValueError(f"pool {label}: serving transport needs a characterized bank-interface clock")
    if floorplan:
        routes = _placed_adapters(die, ports, clock, layer, floorplan, hw.meta.get("floorplan_serving_overrides", {}),
                                 technology)
        return _clock_adapters(hw, ports, routes)
    side = sqrt(die["area_mm2"])
    fraction = design["maximum_track_share"]
    track_budget = die["area_mm2"] * fraction
    corridor_budget = side * fraction
    available_cell_area = die["area_mm2"] - die["placement_budget"]["die_used_mm2"]
    assumptions = {
        "metal_plane": f"{layer} carries these adapters separately from the existing controller and SRAM banks.",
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
    endpoints = endpoint_area(technology)
    directions = len(_SERVING_DIRECTIONS)
    routes = {}
    for name, port in ports.items():
        if set(port) - {"bandwidth_bytes_per_s", "route_length_mm", "placement", "shoreline_mm", "transfer_clock_ghz",
                        "transfer_clock_is_protocol"} or "bandwidth_bytes_per_s" not in port:
            raise ValueError(f"pool {label}, link {name}: state the adapter's bandwidth and optional route length")
        bandwidth = port["bandwidth_bytes_per_s"]
        length = port.get("route_length_mm", side / 2)
        maximum = sqrt(2) * side
        if not _positive(bandwidth) or not _positive(length) or length > maximum:
            raise ValueError(f"pool {label}, link {name}: need positive bandwidth and a route within "
                             f"the {maximum:g} mm die diagonal")
        lane, circuit = _characterize(technology, length, clock, layer)
        if not _positive(lane.lane_rate_gbps) or not _positive(lane.wires_per_bit):
            raise ValueError(f"pool {label}, link {name}: characterization produced no feasible lane rate")
        one_lane_rate = lane.lane_rate_gbps * HZ_PER_GHZ / (BITS_PER_BYTE * lane.wires_per_bit)
        lanes = ceil(bandwidth / one_lane_rate)
        routes[name] = EndpointRoute(
            name=name, host=die["name"], layer=layer, bandwidth_bytes_per_s=lanes * one_lane_rate,
            requested_bytes_per_s=bandwidth, latency_s=lane.latency_ns * NS,

            energy_pj_per_bit=lane.energy_pj_per_bit, idle_w=directions * lanes * lane.leakage_w_per_lane,
            area_mm2=directions * lanes * (circuit.cell_area_um2 + endpoints) / _UM_PER_MM**2,
            available_cell_area_mm2=available_cell_area,
            track_area_mm2=lanes * lane.lane_area_um2 / _UM_PER_MM**2, track_budget_mm2=track_budget,
            lane_count=lanes, lane_rate_gbps=lane.lane_rate_gbps, lane_pitch_um=lane.lane_pitch_um,
            corridor_width_mm=lanes * lane.lane_pitch_um / _UM_PER_MM, corridor_budget_mm=corridor_budget,
            route_length_mm=length, clock_ghz=clock, source=f"{_ADAPTER_SOURCE} {lane.source}",
            assumptions=assumptions,
        )
    limits = [("track_area_mm2", track_budget, f"{layer} track area", "mm²"),
              ("area_mm2", available_cell_area, "endpoint cell area", "mm²")]
    limits.insert(1, ("corridor_width_mm", corridor_budget, f"{layer} corridor width", "mm"))
    for field, budget, budget_label, unit in limits:
        used = sum(getattr(route, field) for route in routes.values())
        if used > budget:
            raise ValueError(f"pool {label}: link adapters {', '.join(routes)} need {used:g} {unit} of "
                             f"{budget_label}, only {budget:g} {unit} available")
    return _clock_adapters(hw, ports, routes)


def _clock_adapters(hw, ports, routes):
    result = {}
    for name, route in routes.items():
        handoffs = adapter_handoffs(hw, route, ports[name].get("transfer_clock_ghz"),
                                    remote_protocol=ports[name].get("transfer_clock_is_protocol", False))
        if handoffs:
            area = sum(bridge.area_mm2 for bridge in handoffs)
            idle = sum(bridge.leakage_w + bridge.idle_clock_w for bridge in handoffs)
            route = replace(route, area_mm2=route.area_mm2 + area, idle_w=route.idle_w + idle,
                            handoffs=handoffs)
        result[name] = route
    if result and sum(route.area_mm2 for route in result.values()) > min(
            route.available_cell_area_mm2 for route in result.values()):
        raise ValueError("hardware.clock_domains: serving adapters and clock handoffs exceed the die cell area")
    return result


def _placed_adapters(die, ports, clock, layer, floorplan, overrides, technology):
    from noblewoods.floorplan import EPS, FIELD, Rect
    from noblewoods.floorplan_routes import Wire, parallel_sources, size_wires

    host = die["name"]
    rect = floorplan["dies"][host]
    box = Rect(0, 0, rect["width_mm"], rect["height_mm"])
    wires = []
    for name, port in sorted(ports.items()):
        geometry = port["placement"]
        share = 1 / len(geometry["paths"])
        for path in geometry["paths"]:
            wires.append(Wire(host, "serving endpoint", name, geometry["block"], path["to"],
                              path["from_mm"], path["to_mm"], clock, port["bandwidth_bytes_per_s"] * share,
                              layer, share=share))
    terminals = {name: Rect(*(block[f"{key}_mm"] for key in ("x", "y", "width", "height")))
                 for name, block in rect["blocks"].items()}
    existing = [row for row in floorplan["routes"] if row["family"] != "serving endpoint"]
    reservations = [row for row in floorplan["track_reservations"] if row["layer"] == layer and row["host"] == host]
    records, limits, cells = size_wires({host: box}, wires, overrides, terminals={host: terminals},
                                       cell_directions=len(_SERVING_DIRECTIONS), reservations=reservations,
                                       existing=existing, bus=floorplan["bus"], technologies={host: technology})
    available = die["area_mm2"] - die["placement_budget"]["die_used_mm2"]
    if cells[host] > available + EPS:
        raise ValueError(f"{FIELD}.dies.{host}: {layer} endpoint cell area needs {cells[host]:g} mm², "
                         f"only {available:g} mm² available")
    fraction = _controller_policy()["maximum_track_share"]
    groups = defaultdict(list)
    for row in records:
        groups[row["link"]].append(row)
    result = {}
    for name, rows in groups.items():
        port = parallel_sources(rows)
        bandwidth = ports[name]["bandwidth_bytes_per_s"]
        geometry = ports[name]["placement"]
        geometry["paths"] = [{key: row[key] for key in ("to", "from_mm", "to_mm", "length_mm", "via_mm") if key in row}
                             for row in rows]
        geometry["length_mm"] = port["length_mm"]
        model = port.get("link_model", {})
        result[name] = EndpointRoute(
            name, host, layer, port.get("bandwidth_bytes_per_s", bandwidth), bandwidth, port["latency_ns"] * NS,
            port["energy_pj_per_bit"], port["idle_w"] + ports[name].get("phy_leakage_w", 0.0),
            port["area_mm2"], available,
            port["track_area_mm2"], box.area * fraction, port["lane_count"], model.get("lane_rate_gbps", float()),
            port.get("lane_pitch_um", float()), sum(row["lane_count"] * row.get("lane_pitch_um", float()) / _UM_PER_MM
                                                for row in rows),
            max(box.width, box.height) * fraction, port["length_mm"], clock, _ADAPTER_SOURCE,
            {"routing": "The port uses its declared attachment or an equal stripe across bank network pins. "
                        "The slowest stripe sets completion, with both endpoint circuit directions installed."})
    floorplan["routes"] = [row for row in floorplan["routes"] if row["family"] != "serving endpoint"] + records
    floorplan["track_limits"] = [row for row in floorplan["track_limits"]
                                if (row["host"], row["layer"]) != (host, layer)] + limits
    return result


@dataclass(frozen=True)
class BufferCopy:
    """One materialized tensor extent and its concrete unicast multiplicity."""

    tensor: str
    bytes_per_copy: float
    copies: int
    max_copies_per_rank: int


def copy_energy_terms(hw, level, accesses, backend, missing):
    """Yield memory and serial-hop charges at the same boundaries as inference."""
    for _, _, value in copy_energy_parts(hw, level, accesses, backend, missing):
        yield value


def copy_energy_parts(hw, level, accesses, backend, missing):
    """Yield (component, resource, pJ) for each charge of ``copy_energy_terms``, in the same order."""
    if level.owner is not None and any(traffic.bytes for traffic in accesses):
        raise ValueError(f"hardware.memory.{level.name}.owner: the copy endpoint needs a shared delivery "
                         f"route to the port owned by hardware.compute.{level.owner}")
    from noblewoods.mappers.base import hop_payload

    serial = {id(row) for row in serial_payload(hw, accesses)}
    for traffic, (useful, dq) in zip(accesses, memory_access_directions(level, accesses, for_energy=True)):
        if not traffic.bytes:
            continue
        value = _level_access_energy_pj(backend, level, traffic, traffic.read_bytes / traffic.bytes, dq_bytes=dq)
        if value is None:
            missing.add(f"memory.{level.name}.energy_pj_per_bit")
        yield "memory", level.name, value
        yield "controller", level.name, controller_energy_pj(level, traffic, dq)
        if id(traffic) not in serial:
            continue
        gaps = request_packet_energy_gaps(hw, level, traffic.read_bytes, traffic.write_bytes)
        # Hops that carry an unstated request packet leave its energy open, not zero.
        missing.update(gaps)
        for name in dict.fromkeys(name for hops in gaps.values() for name in hops):
            if name not in hw.meta.get("floorplan_branches", {}) and hw.link(name).energy_pj_per_bit != 0:
                yield "request", name, None
        for name, command in request_link_bytes(level, (traffic,), ((useful, dq),), hw.links):
            if name in hw.meta.get("floorplan_branches", {}):
                continue
            link = hw.link(name)
            if link.bandwidth_bytes_per_s <= 0:
                # An untimed hop prices its request energy and names its open rate, as on the data route.
                if not link.timing_unknown:
                    raise ValueError(f"hardware.links.{name}: the request route needs a finite payload rate")
                missing.add(f"links.{name}.bandwidth")
            if link.energy_pj_per_bit is None:
                missing.add(f"links.{name}.energy_pj_per_bit")
                yield "request", name, None
            else:
                yield "request", name, BITS_PER_BYTE * command * link.energy_pj_per_bit
        for position, name in enumerate(link_path(level)):
            if name in hw.meta.get("floorplan_branches", {}):
                continue
            link = hw.link(name)
            if link.bandwidth_bytes_per_s <= 0:
                if not link.timing_unknown:
                    raise ValueError(f"hardware.links.{name}: the copy route needs a finite payload rate")
                missing.add(f"links.{name}.bandwidth")
            payload = hop_payload(hw, level, name, useful, traffic)
            value, absent = _link_access_energy_pj(link, level, position, payload, dq)
            missing.update(absent)
            yield "link", name, value

def copy_clock_factors(report):
    logic = getattr(report, "throttle_factor", 1.0)
    memory = getattr(report, "_off_core_clock_factor", 1.0)
    return logic, logic if memory is None else memory


def price_tensor_wires(hw, access, backend, *, heat_j=None, logic=1.0, memory=1.0):
    """Price tensor-only striped traffic at the same branch boundary for every serving policy."""
    service = transfer_times(hw, access, logic, backend, f_off=memory)
    from noblewoods.clock_domains import memory_handoff_service

    visited = []
    work = handoffs(hw, access, flows=visited)
    bridges = clock_charges(hw, work, logic, memory)
    if heat_j is not None:
        carrier = (hw.meta.get("fabric", {}).get("carrier_link") or {}).get("from")
        for pair in work:
            if charge := bridges.get(bridge_component(pair)):
                bridge = hw.meta["_clock_bridges"][pair]
                node = hw.compute[0].name if bridge.on_logic_die or not carrier else carrier
                heat_j[node] += charge[1]
    energy = sum(joules for _, joules in bridges.values())
    if hw.meta.get("floorplan_branches"):
        from noblewoods.floorplan_traffic import placed_link_service

        times, energies = placed_link_service(hw, access, (), energy_activity=lambda _, __, activity: activity)
        characterized_compute = any(unit.vector_instructions for unit in hw.compute)
        for name, seconds in times.items():
            component = f"link:{name}"
            default = "logic" if characterized_compute and hw.link(name).transfer_clock_ghz is not None else "memory"
            factor = logic if clock_side(hw, component, default) == "logic" else memory
            service[component] = seconds / factor
        energy += sum(energies.values())
        if heat_j is not None:
            for name, joules in energies.items():
                heat_j[name] += joules
    memory_handoff_service(hw, access, work, visited, bridges, service, logic=logic, memory=memory)
    return service, energy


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
    byte_count, energy_pj, peak_rank_pj = float(), float(), float()
    seen, path_times = set(), defaultdict(float)
    missing_energy = set()
    resident = defaultdict(dict)
    enabled = report.options.get("include_latency", DEFAULT_INCLUDE_LATENCY)
    logic, memory = copy_clock_factors(report)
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
        service, placed_energy_j = price_tensor_wires(hw, staged, backend, logic=logic, memory=memory)
        copy_energy_pj = placed_energy_j / PJ
        if placed_energy_j:
            energy_pj += copy.copies * placed_energy_j / PJ
        for resource, seconds in service.items():
            path_times[resource] += copy.max_copies_per_rank * seconds
        resident[record.level][copy.tensor] = (
            LevelTraffic(write_bytes=copy.max_copies_per_rank * copy.bytes_per_copy) if writes else
            LevelTraffic(read_bytes=copy.max_copies_per_rank * copy.bytes_per_copy))
        byte_count += copy.bytes_per_copy * copy.copies
        for tier, charged in staged.items():
            level = level_by_name(hw, tier)
            for value in copy_energy_terms(hw, level, charged.values(), backend, missing_energy):
                if value is not None:
                    copy_energy_pj += value
                    energy_pj += copy.copies * value
        peak_rank_pj += copy.max_copies_per_rank * copy_energy_pj
    # One set of paths per rank's whole transfer. Each tier and link drains at
    # the service charged for all of its copies and tensors.
    paths = (charge_paths(memory_paths(hw, with_staging(hw, dict(resident)), backend), path_times,
                          logic=logic, memory=memory)
             if enabled and resident else ())
    if hw.meta.get("range_memory_delays"):
        from noblewoods.range_transport import require_copy_clock

        require_copy_clock(report, paths, label)
    seconds, latency = endpoint_completion(paths, path_times, enabled=enabled, logic=logic, memory=memory)
    return TransferLeg(seconds=seconds, energy_j=None if missing_energy else energy_pj * PJ,
                       wire_bytes=byte_count, memory_completion=latency, missing_energy=tuple(sorted(missing_energy)),
                       peak_rank_energy_j=None if missing_energy else peak_rank_pj * PJ)
