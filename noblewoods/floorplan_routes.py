"""Compile placement distances into the existing upper-metal wire model."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from heapq import heappop, heappush
from math import ceil, inf, isclose, isfinite

from noblewoods.clock_domains import routing_clock
from noblewoods.fabric_routes import _characterize, _controller_policy
from noblewoods.floorplan import EPS, FIELD, distance, integer, mapping, number, reticle_dimensions
from noblewoods.lane_allocation import maximize_minimum, trim_to_demand
from noblewoods.spec import LinkModel
from silicon.links import _boundary_ff
from noblewoods.process_wires import RoutingStack, endpoint_area, routing_stack

_WHOLE_PORT_SHARE = 1.0
_TRACK_SHARE_BASIS = "Round-number design budget reserving half the plane for data routes and half for other use."


class BusTimingError(ValueError):
    def __init__(self, message, ceiling_ghz):
        super().__init__(message)
        self.ceiling_ghz = ceiling_ghz


@dataclass
class Wire:
    host: str
    family: str
    link: str
    start: str
    end: str
    a: tuple
    b: tuple
    clock: float
    requested: float
    layer: str
    source: str = "placement"
    slot: int | None = None
    region: int | None = None
    share: float = _WHOLE_PORT_SHARE
    channels: tuple | None = None
    tier: str | None = None
    source_supply: float | None = None
    start_block: str | None = None
    via: tuple = ()

    @property
    def length(self):
        return sum(distance(a, b) for a, b in zip(self.points, self.points[1:]))

    @property
    def points(self):
        return self.a, *self.via, self.b

    def record(self, **costs):
        return {"family": self.family, "host": self.host, "link": self.link,
                "from": self.start, "to": self.end, "from_mm": self.a, "to_mm": self.b,
                "length_mm": self.length, "length_source": self.source, "source_share": self.share,
                **({"from_block": self.start_block} if self.start_block else {}),
                **({"via_mm": self.via} if self.via else {}),
                **({"bank_slot": self.slot} if self.slot is not None else {}),
                **({"region": self.region} if self.region is not None else {}),
                **({"pseudochannel_slots": self.channels, "tier": self.tier,
                    "source_supply_bytes_per_s": self.source_supply} if self.channels is not None else {}), **costs}


@dataclass(frozen=True)
class Lane:
    wire: Wire
    model: LinkModel
    bytes_per_s: float
    bundles: int
    cell_mm2: float
    crossing: dict | None

    @property
    def pitch_mm(self):
        return self.bundles * self.model.lane_pitch_um / 1000

    @property
    def track_mm2(self):
        return self.bundles * self.model.lane_area_um2 / 1e6


def _segments(box, a, b):
    """A Manhattan route crosses each intervening open cut once."""
    x, y = a
    xx, yy = b
    for axis, start, end, extent in (("horizontal", x, xx, box.height), ("vertical", y, yy, box.width)):
        if abs(end - start) > EPS:
            yield axis, min(start, end), max(start, end), extent


def bus_organization(raw, technology=None):
    field = f"{FIELD}.bus"
    mapping(raw, field, (), ("layers", "track_share", "clock_ghz", "handoff_cycles"))
    policy = _controller_policy(technology)
    tech = routing_stack(policy["technology"])
    planes = raw.get("layers", [policy["layer"]])
    if (not isinstance(planes, list) or not planes or
            any(not isinstance(layer, str) or layer not in tech.metal or not tech.layer(layer).pitch_um
                for layer in planes) or len(set(planes)) != len(planes)):
        raise ValueError(f"{field}.layers: give distinct characterized layers from {', '.join(tech.metal)}")
    share = number(raw.get("track_share", policy["maximum_track_share"]), f"{field}.track_share", positive=True)
    if share > 1:
        raise ValueError(f"{field}.track_share: give a fraction at most 1")
    clock = number(raw["clock_ghz"], f"{field}.clock_ghz", positive=True) if "clock_ghz" in raw else None
    handoff = {}
    if "handoff_cycles" in raw:
        field_cycles = f"{field}.handoff_cycles"
        cycles = integer(raw["handoff_cycles"], field_cycles, positive=True)
        number(cycles, field_cycles, positive=True)
        handoff["handoff_cycles"] = cycles
    if clock is not None and not isfinite(handoff.get("handoff_cycles", policy["placement"]["handoff_cycles"]) / clock):
        raise ValueError(f"{field}.clock_ghz: give a clock with a finite modeled handoff time")
    return {"layers": planes, "track_share": share, "clock_ghz": clock, **handoff}


def bus_defaults(placement, process):
    raw = placement.data["floorplan"].get("bus", {})
    bus = placement.bus
    defaults = {}

    def add(field, value, basis, sensitivity):
        defaults[field] = {"classification": "default assumption", "value": value,
                           "basis": basis, "sensitivity": sensitivity}

    reticle = placement.policy["reticle_field"]
    short, long = reticle_dimensions(placement.policy)
    add("reticle.aspect_ratio", reticle["aspect_ratio"], reticle["source"],
        f"At the selected area the sides are {short:.3g} × {long:.3g} mm. "
        "Multiplying the ratio by a factor divides the short side and multiplies the long side by its square root.")
    policy = _controller_policy(process.wiring_technology)["placement"]
    add("wire.maximum_wire_perimeters", policy["maximum_wire_perimeters"], policy["assumptions"]["maximum_wire_perimeters"],
        "The maximum accepted route length scales in direct proportion to the perimeter count.")
    if "layers" not in raw:
        add("bus.layers", bus["layers"],
            f"One characterized {process.routing_label} upper-metal plane, {bus['layers'][0]}.",
            "An identical additional plane doubles the raw per-edge, per-cut and layer-area budgets.")
    if "track_share" not in raw:
        add("bus.track_share", bus["track_share"], _TRACK_SHARE_BASIS,
            "Half or 1.5 times the share gives half or 1.5 times the track budget before whole-lane rounding.")
    if "clock_ghz" not in raw:
        add("bus.clock_ghz", bus["clock_ghz"], "Use the process routing clock capped by the placed wire timing ceiling.",
            "At fixed width, the wire rate is proportional to clock up to the characterized lane ceiling.")
    if placement.track_reservations or any(row["family"] != "controller" and row.get("lane_count")
                                           for row in placement.records):
        add("endpoint.track_share", _controller_policy()["maximum_track_share"], _TRACK_SHARE_BASIS,
            "Reserved edge, cut and layer-area budgets scale in direct proportion to track share.")
    crossing = next((stripe["clock_crossing"] for row in placement.records for stripe in row.get("planes", (row,))
                     if "clock_crossing" in stripe), None)
    if crossing and "handoff_cycles" not in raw:
        cycles = policy["handoff_cycles"]
        per_cycle = crossing["latency_ns"] / cycles
        add("bus.handoff_cycles", cycles, policy["assumptions"]["handoff_cycles"],
            f"One fewer or one more stage per end gives {per_cycle * (cycles - 1):.3g} or "
            f"{per_cycle * (cycles + 1):.3g} ns per traversal. "
            "Register energy, area and leakage scale with the stage count.")
    return defaults


def allocate_lanes(routes, sized, constraints, host):
    """Reserve fixed conductors and maximize automatic branches' normalized service."""
    counts = [0] * len(sized)
    affected = [[] for _ in counts]
    spare = [capacity for _, _, capacity, _ in constraints]
    for resource, (_, _, _, coefficients) in enumerate(constraints):
        for index, cost in coefficients.items():
            affected[index].append((resource, cost))

    def limit(index, count):
        return next((resource for resource, cost in affected[index] if cost * count > spare[resource] + EPS), None)

    def reserve(index, count):
        counts[index] += count
        for resource, cost in affected[index]:
            spare[resource] -= cost * count

    def fail(index, count, resource):
        layer, label, capacity, costs = constraints[resource]
        needed = sum(counts[i] * cost for i, cost in costs.items()) + costs[index] * count
        raise ValueError(f"{FIELD}.dies.{host}: {layer} {label} needs {needed:g}, only {capacity:g} available "
                         "with declared allocations and one lane per automatic route")

    binding = ["requested rate"] * len(routes)
    service = [0.0] * len(routes)
    targets = []
    for wire, candidates, _ in routes:
        if len(candidates) == 1:
            rate = sized[candidates[0]].bytes_per_s
            targets.append(ceil(wire.requested / rate) * rate)
        else:
            targets.append(wire.requested)
    # Reserve every fixed bundle first, then ensure all automatic routes can operate.
    for route, (_, candidates, fixed) in enumerate(routes):
        if fixed is not None:
            index, = candidates
            if (resource := limit(index, fixed)) is not None:
                fail(index, fixed, resource)
            reserve(index, fixed)
            binding[route] = "declared allocation"

    fixed_counts = counts.copy()
    multi_plane = any(len(candidates) > 1 for _, candidates, _ in routes)
    # Break equal-rate ties by geometry. Renumbering channel groups changes
    # address attribution, but the same placed conductors must still fit.
    order = sorted(range(len(routes)), key=lambda i: (routes[i][0].family, routes[i][0].points, routes[i][0].share))
    priority = {route: index for index, route in enumerate(order)}

    def reset(allocation):
        counts[:] = fixed_counts
        for resource, (_, _, capacity, costs) in enumerate(constraints):
            spare[resource] = capacity - sum(counts[i] * cost for i, cost in costs.items())
        for index, count in enumerate(allocation):
            reserve(index, count - counts[index])

    for route in sorted(order, key=lambda route: len(routes[route][1])):
        wire, candidates, fixed = routes[route]
        if fixed is not None:
            continue
        index = next((i for i in candidates if limit(i, 1) is None), None)
        if index is None:
            if multi_plane:
                witness = maximize_minimum(routes, [lane.bytes_per_s for lane in sized],
                                           constraints, targets, fixed_counts, EPS, bootstrap=True)
                if witness is not None:
                    reset(witness)
                    break
            fail(candidates[0], 1, limit(candidates[0], 1))
        reserve(index, 1)

    def grow():
        queue = []
        for route, (wire, candidates, fixed) in enumerate(routes):
            if fixed is None:
                service[route] = sum(counts[i] * sized[i].bytes_per_s for i in candidates)
                binding[route] = "requested rate"
                if service[route] < targets[route]:
                    heappush(queue, (service[route] / wire.share, priority[route], route))
        while queue:
            _, _, route = heappop(queue)
            wire, candidates, _ = routes[route]
            index = next((i for i in candidates if limit(i, 1) is None), None)
            if index is None:
                binding[route] = constraints[limit(candidates[-1], 1)][1]
                continue
            reserve(index, 1)
            service[route] = sum(counts[i] * sized[i].bytes_per_s for i in candidates)
            if service[route] < targets[route]:
                heappush(queue, (service[route] / wire.share, priority[route], route))

    grow()
    if multi_plane:
        # Non-controller conductors retain the service installed by the joint
        # progressive allocation. Optimize stripes within the remaining bus.
        bus_routes = [(wire, candidates, fixed if wire.family == "controller" else counts[candidates[0]])
                      for wire, candidates, fixed in routes]
        rates = [lane.bytes_per_s for lane in sized]
        optimal = maximize_minimum(bus_routes, rates, constraints, targets, counts, EPS)
        if optimal != counts:
            reset(optimal)
            grow()
        while (trimmed := trim_to_demand(routes, rates, targets, counts)) != counts:
            reset(trimmed)
            grow()
    return counts, binding


def _terminal_crossings(rect, a, b):
    """Count exits and entries along the horizontal-then-vertical jog."""
    x, y = a
    xx, yy = b
    for start, end, transverse, low, high, first, last, extent, near, far in (
        (x, xx, y, rect.x, rect.right, rect.y, rect.top, rect.height, "west", "east"),
        (y, yy, xx, rect.y, rect.top, rect.x, rect.right, rect.width, "south", "north"),
    ):
        if first - EPS <= transverse <= last + EPS:
            left, right = sorted((start, end))
            # Include an endpoint pin on the block edge, even when all
            # conductor length in this direction lies outside the block.
            if left < low - EPS and right >= low - EPS:
                yield near, extent
            if right > high + EPS and left <= high + EPS:
                yield far, extent


def _track_constraints(box, terminals, sized, fraction, trees=(), installed=()):
    rows = defaultdict(list)
    edge_costs = defaultdict(lambda: defaultdict(float))
    edge_lengths = {}
    area = {}
    for index, wire, pitch, track_area in [
        *((i, lane.wire, lane.pitch_mm, lane.track_mm2) for i, lane in sized.items()),
        *((-i, wire, pitch, track_area) for i, (wire, pitch, track_area) in enumerate(installed, 1)),
    ]:
        area[index] = track_area
        endpoints = dict.fromkeys((wire.start_block or wire.start, wire.end))
        for a, b in zip(wire.points, wire.points[1:]):
            for block in endpoints:
                if block in terminals:
                    for edge, length in _terminal_crossings(terminals[block], a, b):
                        edge_lengths[block, edge] = length
                        edge_costs[block, edge][index] += pitch
            for axis, low, high, extent in _segments(box, a, b):
                rows[axis].append((low, high, extent, index, pitch))
    for (block, edge), costs in sorted(edge_costs.items()):
        yield f"edge access {block} {edge}", edge_lengths[block, edge] * fraction, costs
    for i, (rect, width, length) in enumerate(trees, len(installed) + 1):
        # The SRAM macro model exposes a root-to-leaf electrical path and
        # active port width. Reserve that bundle inside its region, with the
        # full root width available to cross either axis within the region.
        rows["horizontal"].append((rect.x, rect.right, box.height, -i, width))
        rows["vertical"].append((rect.y, rect.top, box.width, -i, width))
        area[-i] = width * length
    for axis, entries in rows.items():
        boundaries = sorted({p for low, high, *_ in entries for p in (low, high)})
        for low, high in zip(boundaries, boundaries[1:]):
            if high - low <= EPS:
                continue
            mid = (low + high) / 2
            costs = defaultdict(float)
            for start, end, _, i, pitch in entries:
                if start < mid < end:
                    costs[i] += pitch
            if costs:
                yield f"{axis} cut at {mid:.1f} mm", entries[0][2] * fraction, costs
    yield "track area", box.area * fraction, area


def _bus_crossing(tech, lane, wire, core_clock, cycles):
    if isinstance(tech, RoutingStack):
        raise ValueError(f"{FIELD}.bus.clock_ghz: {tech.name} requires a characterized clock crossing")
    # Both ends have data registers at both clock domains for bidirectional traffic.
    # On any given traversal only the receiving chain at each end clocks the bit.
    registers = cycles * 2
    installed = registers * len(("send", "receive"))
    clock_energy, switching, leak, area = _boundary_ff(tech, lane.vdd, 1.0, registers)
    return {
        "core_clock_ghz": core_clock, "bus_clock_ghz": wire.clock, "receiving_cycles_per_end": cycles,
        "latency_ns": cycles / core_clock + cycles / wire.clock, "registers_per_lane": registers,
        "installed_registers_per_lane": installed,
        "fixed_pj_per_bit": clock_energy, "switching_pj_per_toggle": switching,
        "idle_w_per_lane": tech.leak_power_uw(leak * installed / registers, lane.vdd) / 1e6,
        "area_um2_per_lane": installed * area,
        "source": "Rate-matched handoff timing budget. Register costs use the characterized D flip-flop.",
    }


def size_wires(outlines, wires, route_overrides, *, terminals=None, cell_directions=1, bus=None,
               core_clock=None, timing=None, reservations=(), existing=(), technologies=None,
               bus_layers_declared=True):
    by_host = defaultdict(list)
    for wire in wires:
        by_host[wire.host].append(wire)
    for row in reservations:
        by_host[row["host"]]
    overrides = dict(route_overrides)
    records, track_limits, cell_area = [], [], defaultdict(float)
    for host, group in by_host.items():
        policy = _controller_policy(technologies[host] if technologies is not None else None)
        tech = routing_stack(policy["technology"])
        fraction = policy["maximum_track_share"]
        endpoints = endpoint_area(policy["technology"])
        box = outlines[host]
        routes, sized, by_plane = [], [], defaultdict(dict)
        for wire in group:
            is_bus = bus is not None and wire.family == "controller"
            planes = bus["layers"] if is_bus and bus_layers_declared else [wire.layer]
            if any(layer not in tech.metal for layer in planes):
                raise ValueError(f"{FIELD}.bus.layers: {host} uses {tech.name}; choose from {', '.join(tech.metal)}")
            allocation = overrides.pop((host, wire.start, wire.end), (None, None, None, ()))
            path, fixed, bandwidth, waypoints, *routing = allocation
            plane, separate = routing or (None, False)
            if plane is not None:
                if plane not in planes:
                    raise ValueError(f"{path}.plane: choose from {', '.join(planes)}")
                planes = [plane]
            if (fixed is not None or bandwidth is not None) and len(planes) > 1:
                raise ValueError(f"{path}.plane: select a plane for a declared allocation on a multi-plane bus")
            if separate and wire.family != "collective endpoint":
                raise ValueError(f"{path}.separate_directions: applies to collective endpoint wires")
            for i, (x, y) in enumerate(waypoints):
                if x > box.width + EPS or y > box.height + EPS:
                    raise ValueError(f"{path}.via_mm[{i}]: outside die")
            wire = replace(wire, via=waypoints)
            length = wire.length
            # Scope the repeater model to die-scale wiring before building
            # any sizing grid. Repeated backtracking still counts in full.
            perimeters = policy["placement"]["maximum_wire_perimeters"]
            max_length = perimeters * (2 * (box.width + box.height))
            if length > max_length + EPS:
                raise ValueError(f"{path}.via_mm: route length {length:g} mm exceeds the modeled "
                                 f"limit of {perimeters:g} die perimeters ({max_length:g} mm)")
            if length <= EPS:
                if fixed is not None or bandwidth is not None or separate:
                    raise ValueError(f"{path}: coincident pins need no tracks")
                records.append(wire.record(length_mm=float(), lane_count=int(), energy_pj_per_bit=float(),
                                           latency_ns=float(), idle_w=float(), track_area_mm2=float(),
                                           area_mm2=float(), layer=planes[0], binding="coincident pins",
                                           effective_bytes_per_s=wire.requested))
                continue
            candidates, ceilings = [], []
            for layer in planes:
                lane, circuit = _characterize(policy["technology"], length, wire.clock, layer, placed=True)
                ceilings.append(circuit.link_rate_gbps)
                if is_bus and wire.clock != core_clock and not isclose(lane.lane_rate_gbps, wire.clock, rel_tol=EPS):
                    # This source-synchronous bus launches one bit on every lane per cycle.
                    continue
                rate = lane.lane_rate_gbps * 1e9 / (8 * lane.wires_per_bit)
                if bandwidth is not None:
                    if bandwidth > wire.requested * 8 / 1e9:
                        raise ValueError(f"{path}.rate_gbps: exceeds the source or consumer demand")
                    fixed = ceil(bandwidth * 1e9 / (8 * rate))
                crossing = (_bus_crossing(tech, lane, wire, core_clock,
                                          bus.get("handoff_cycles", policy["placement"]["handoff_cycles"]))
                            if is_bus and wire.clock != core_clock else None)
                copies = len(("send", "receive")) if separate else 1
                cells = max(copies, cell_directions) * (circuit.cell_area_um2 + endpoints)
                if crossing:
                    cells += crossing["area_um2_per_lane"]
                item = Lane(replace(wire, layer=layer), lane, rate, copies, cells / 1e6, crossing)
                index = len(sized)
                candidates.append(index)
                sized.append(item)
                by_plane[layer][index] = item
            if not candidates:
                raise BusTimingError(
                    f"{FIELD}.bus.clock_ghz: {wire.clock:g} GHz exceeds the characterized lane rate "
                    f"on {host} {wire.start} → {wire.end} ({', '.join(planes)}); lower the bus clock",
                    max(ceilings))
            routes.append((wire, candidates, fixed))

        constraints, occupied = [], []
        blocks = (terminals or {}).get(host, {})
        trees_on_plane = defaultdict(list)
        for row in reservations:
            if row["host"] == host:
                trees_on_plane[row["layer"]].append((blocks[row["block"]], row["width_mm"], row["length_mm"]))
                by_plane[row["layer"]]
        installed_on_plane = defaultdict(list)
        for row in existing:
            if row["host"] != host or not row.get("lane_count"):
                continue
            for stripe in row.get("planes", (row,)):
                layer = stripe["layer"]
                if layer in by_plane:
                    old = Wire(host, row["family"], row["link"], row["from"], row["to"],
                               row["from_mm"], row["to_mm"], 0, 0, layer,
                               start_block=row.get("from_block"), via=row.get("via_mm", ()))
                    installed_on_plane[layer].append((old, stripe["lane_count"] * stripe["lane_pitch_um"] / 1000,
                                                      stripe["track_area_mm2"]))
        for layer, candidates in by_plane.items():
            trees = trees_on_plane[layer]
            installed = installed_on_plane[layer]
            installed_bus = [part for part in installed if part[0].family == "controller"]
            installed_other = [part for part in installed if part[0].family != "controller"]
            bus_wires = {i: lane for i, lane in candidates.items() if lane.wire.family == "controller"}
            other = {i: item for i, item in candidates.items() if i not in bus_wires}
            bus_share = bus["track_share"] if bus is not None and (bus_wires or installed_bus) else fraction
            combined_share = max(bus_share, fraction) if other or trees or installed else bus_share
            def add_constraints(label_prefix, parts, share, tree_parts=(), fixed_parts=()):
                for label, cap, costs in _track_constraints(box, blocks, parts, share, tree_parts, fixed_parts):
                    used = sum(cost for index, cost in costs.items() if index < 0)
                    if used > cap + EPS:
                        raise ValueError(f"{FIELD}.dies.{host}: {layer} {label} needs {used:g} for installed tracks, "
                                         f"only {cap:g} available")
                    occupied.append(used)
                    constraints.append((layer, label_prefix + label, cap - used,
                                        {index: cost for index, cost in costs.items() if index >= 0}))
            add_constraints("", candidates, combined_share, trees, installed)
            if (bus_wires or installed_bus) and bus_share < combined_share:
                add_constraints("bus ", bus_wires, bus_share, fixed_parts=installed_bus)
            if (other or trees or installed_other) and fraction < combined_share:
                add_constraints("other ", other, fraction, trees, installed_other)
        counts, bindings = allocate_lanes(routes, sized, constraints, host)
        for (layer, label, capacity, coefficients), baseline in zip(constraints, occupied):
            used = sum(counts[i] * cost for i, cost in coefficients.items())
            track_limits.append(dict(host=host, layer=layer, limit=label, capacity=capacity + baseline,
                                     used=used + baseline, reserved_for_installed=baseline,
                                     unit="mm²" if label.endswith("track area") else "mm"))
        for (_, candidates, _), binding in zip(routes, bindings):
            stripes = []
            for index in candidates:
                count = counts[index]
                if not count:
                    continue
                lane = sized[index]
                wire, crossing = lane.wire, lane.crossing
                model = asdict(lane.model)
                model.update(name=wire.link, lanes=count, shared_directions=lane.bundles == 1,
                             transfer_clock_ghz=wire.clock)
                idle = max(lane.bundles, cell_directions) * lane.model.leakage_w_per_lane * count
                if crossing:
                    model["latency_ns"] += crossing["latency_ns"]
                    model["fixed_pj_per_bit"] += crossing["fixed_pj_per_bit"]
                    model["switching_pj_per_toggle"] += crossing["switching_pj_per_toggle"]
                    model["energy_pj_per_bit"] += (crossing["fixed_pj_per_bit"]
                                                   + lane.model.activity * crossing["switching_pj_per_toggle"])
                    idle += count * crossing["idle_w_per_lane"]
                    model["leakage_w_per_lane"] = idle / count
                    model["assumptions"] = {**model["assumptions"], "bus_clock_crossing": crossing["source"]}
                stripes.append(dict(layer=wire.layer, lane_count=lane.bundles * count, lanes_per_direction=count,
                                    bandwidth_bytes_per_s=lane.bytes_per_s * count,
                                    energy_pj_per_bit=model["energy_pj_per_bit"],
                                    latency_ns=model["latency_ns"], idle_w=idle, area_mm2=lane.cell_mm2 * count,
                                    track_area_mm2=lane.bundles * lane.model.lane_area_um2 * count / 1e6,
                                    lane_pitch_um=lane.model.lane_pitch_um, link_model=model,
                                    **({"clock_crossing": crossing} if crossing else {})))
            physical = stripes[0] if len(stripes) == 1 else _parallel_planes(stripes)
            # Report one logical wire per bank/source; the plane ledger retains each installed bundle.
            physical = {**physical, "requested_bytes_per_s": wire.requested,
                        "effective_bytes_per_s": min(physical["bandwidth_bytes_per_s"], wire.requested),
                        "binding": binding}
            records.append(wire.record(**physical))
            cell_area[host] += physical["area_mm2"]
    if overrides:
        (path, *_), *_ = overrides.values()
        raise ValueError(f"{path}: no placed wire matches host, from and to")
    return records, track_limits, cell_area


def _parallel_planes(stripes):
    rate = sum(row["bandwidth_bytes_per_s"] for row in stripes)
    count = sum(row["lane_count"] for row in stripes)
    result = {key: sum(row[key] for row in stripes) for key in ("area_mm2", "track_area_mm2", "idle_w")}
    model = dict(stripes[0]["link_model"])
    for key in ("energy_pj_per_bit", "fixed_pj_per_bit", "switching_pj_per_toggle"):
        model[key] = sum(row["link_model"][key] * (row["bandwidth_bytes_per_s"] / rate) for row in stripes)
    model.update(lanes=count, lane_rate_gbps=rate * 8 * model["wires_per_bit"] / (1e9 * count),
                 latency_ns=max(row["latency_ns"] for row in stripes), leakage_w_per_lane=result["idle_w"] / count,
                 lane_area_um2=result["track_area_mm2"] * 1e6 / count,
                 lane_pitch_um=max(row["lane_pitch_um"] for row in stripes),
                 derived_from={**(model.get("derived_from") or {}), "layer": None})
    return dict(result, layer=None, planes=stripes, lane_count=count, lanes_per_direction=count,
                bandwidth_bytes_per_s=rate, energy_pj_per_bit=model["energy_pj_per_bit"],
                latency_ns=model["latency_ns"], lane_pitch_um=model["lane_pitch_um"], link_model=model)


def _channel_groups(placement, device, host, port):
    block = placement.blocks[host][port]
    org = device["organization"]
    channels = org["channels_per_instance"]
    pseudo = org["pseudochannels_per_channel"]
    field = f"{FIELD}.dies.{host}.blocks.{port}.channel_groups"
    if block.channel_groups:
        groups = block.channel_groups
        if sum(count for count, _ in groups) != channels:
            raise ValueError(f"{field}: group counts must sum to {channels} physical channels")
    else:
        box = block.rect
        def pin(i):
            offset = (i + 0.5) / channels
            if block.side in ("east", "west"):
                return (box.right if block.side == "west" else box.x), box.y + offset * box.height
            if block.side in ("south", "north"):
                return box.x + offset * box.width, (box.top if block.side == "south" else box.y)
            return box.x + offset * box.width, block.pin("bus")[1]
        groups = tuple((1, pin(i)) for i in range(channels))
    first = int(port.rsplit("/", 1)[1]) * channels * pseudo
    for group, (count, pin) in enumerate(groups):
        last = first + count * pseudo
        yield f"{port}/channel_group/{group}", pin, (first, last), count / (channels * device["instances"])
        first = last


def wire_groups(placement, levels, topology, profile, timing):
    from noblewoods.fabric import _sku

    clock = profile["compute"][0]["freq_ghz"]
    automatic_bus = placement.bus["clock_ghz"] is None
    placement.bus["clock_ghz"] = bus_clock = placement.bus["clock_ghz"] or routing_clock(profile)
    peak = max(profile["ingress"]["peak_bytes_per_s"].values())
    compute, carrier, banks = placement.compute, placement.carrier, placement.banks
    arrays = [f"array/{slot}" for slot in range(banks)]
    technologies = placement.wire_technologies
    wires = []
    delivery_paths = {}

    def add(host, family, name, start, end, *, slot=None, region=None, source="placement", start_block=None,
            requested=peak / banks, pin=None, share=_WHOLE_PORT_SHARE, channels=None, tier=None, supply=None):
        blocks = placement.blocks[host]
        a = blocks[start].pin("bus") if pin is None else pin
        b = blocks[end].pin("network" if family == "collective endpoint" else "bus")
        route_clock = bus_clock if family == "controller" else clock
        layer = _controller_policy(technologies[host])["layer"]
        wires.append(Wire(host, family, name, start, end, a, b, route_clock, requested, layer, source, slot,
                          region, share, channels, tier, supply, start_block))

    host_tiers = defaultdict(list)
    for level in levels:
        tier = level["name"]
        if tier in placement.connectors:
            host_tiers[placement.tiers[tier]["host"]].append(tier)
    length_sources = {}
    for host, tiers in host_tiers.items():
        if tiers:
            length_sources[host] = placement.use_length(
                next(row for row in placement.data["dies"] if row["name"] == host),
                "controller_length_mm", f"dies.{host}.controller_length_mm", None)
    if carrier and compute not in length_sources:
        length_sources[compute] = placement.use_length(
            next(row for row in placement.data["dies"] if row["name"] == compute),
            "controller_length_mm", f"dies.{compute}.controller_length_mm", None)
    for level in levels:
        tier = level["name"]
        ports = placement.connectors.get(tier)
        if not ports:
            continue
        host = placement.tiers[tier]["host"]
        demand = min(peak, level["bandwidth_bytes_per_s"])
        name = f"{host}_controller_to_bank"
        if len(host_tiers[host]) > 1 or host == compute and carrier:
            name += f"/{tier}"
        delivery_paths[tier] = name
        device = level.get("dram_timing") or topology[tier]["controller_device"]
        for port in ports:
            for start, pin, channels, share in _channel_groups(placement, device, host, port):
                # A carrier sends the group through one shared leg to its bond.
                # All bank flows share those wires and the bond, once per byte.
                for slot, end in enumerate(arrays if host == compute else ["bond/carrier"]):
                    add(host, "controller", name, start, end, slot=slot if host == compute else None,
                        pin=pin, share=share, channels=channels, tier=tier, source=length_sources[host], start_block=port,
                        requested=demand * share / (banks if host == compute else 1),
                        supply=level["bandwidth_bytes_per_s"] * share)
    if carrier:
        for slot, end in enumerate(arrays):
            add(compute, "controller", f"{compute}_controller_to_bank", "bond/carrier", end,
                slot=slot, source=length_sources[compute])

    for tier, decl in placement.tiers.items():
        if decl.get("kind") == "cache":
            level = next(level for level in levels if level["name"] == tier)
            rate = min(peak, level["bandwidth_bytes_per_s"]) / banks
            for slot, array in enumerate(arrays):
                add(compute, "SRAM gap", f"{tier}_sram_gap", f"sram/{tier}/0/0", array, slot=slot,
                    region=0, requested=rate)
            continue
        sku = _sku(decl["technology"], "memory")
        if sku["backend"] != "openram":
            continue
        host = decl["host"]
        instances = decl.get("instances", placement.policy["default_instances"])
        regions = decl.get("regions", sku["regions"])
        total = regions * instances
        if total > banks:
            raise ValueError(f"{FIELD}.dies.{host}.blocks: SRAM tier {tier} has {total} regions for {banks} bank slots")
        source = placement.use_length(decl, "length_mm", f"tiers.{tier}.length_mm", None)
        for slot, array in enumerate(arrays):
            region = slot % total
            instance, local = divmod(region, regions)
            if slot < total:
                tree = placement.track_trees[tier]
                pitch = routing_stack(technologies[host]).layer(tree["layer"]).pitch_um / 1000
                placement.track_reservations.append({**tree, "host": host, "block": f"sram/{tier}/{instance}/{local}",
                                                     "width_mm": tree["lanes"] * pitch,
                                                     "track_area_mm2": tree["lanes"] * pitch * tree["length_mm"]})
            end = array if host == compute else "bond/carrier"
            # A carrier region has one physical trunk to the bond, shared by its slots.
            if host != compute and slot >= total:
                continue
            add(host, "SRAM gap", f"{tier}_sram_gap", f"sram/{tier}/{instance}/{local}", end, slot=slot,
                region=region, source=source, requested=peak / (banks if host == compute else total))

    for name in ("within", "between"):
        if decl := placement.data["system"].get(name):
            host = decl["host"]
            for port in range(decl["links_per_chip"]):
                start = f"collective/{name}/{port}"
                attachment = placement.blocks[host][start].attach_to
                if host != compute:
                    # A carrier port enters the compute fabric through the shared bond.
                    raise ValueError(f"{FIELD}.dies.{host}.blocks.{start}: collective placement needs a compute-die port")
                ends = [attachment] if attachment else arrays
                share = 1 / len(ends)
                requested = decl["lanes"] * decl["lane_gbps"] * 1e9 / 8
                for end in ends:
                    add(host, "collective endpoint", f"fabric_{name}", start, end, share=share,
                        requested=requested * share)
    serving = {k: value for k, value in placement.route_overrides.items()
               if k[1].startswith("serving/") and placement.serving}
    terminals = {host: {name: block.rect for name, block in blocks.items()}
                 for host, blocks in placement.blocks.items()}
    overrides = {k: value for k, value in placement.route_overrides.items() if k not in serving}
    while True:
        try:
            records, limits, cells = size_wires(
                placement.outlines, wires, overrides, terminals=terminals, bus=placement.bus,
                core_clock=clock, timing=timing, reservations=placement.track_reservations,
                technologies=technologies, bus_layers_declared=placement.bus_layers_declared)
            break
        except BusTimingError as error:
            if not automatic_bus or not 0 < error.ceiling_ghz < bus_clock:
                raise
            placement.bus["clock_ghz"] = bus_clock = error.ceiling_ghz
            wires = [replace(wire, clock=bus_clock) if wire.family == "controller" else wire for wire in wires]
    placement.serving_overrides = serving
    placement.records.extend(records)
    placement.track_limits.extend(limits)
    placement.cell_area.update(cells)
    return delivery_paths


def parallel_sources(rows):
    """Equivalent service of a striped payload, retaining every physical conductor."""
    if len(rows) == 1:
        return rows[0]
    models = [row["link_model"] for row in rows if row["lane_count"]]
    installed = sum(row.get("bandwidth_bytes_per_s", float()) for row in rows)
    aggregate_rate = min(row.get("bandwidth_bytes_per_s", inf) / row["source_share"] for row in rows)
    capacity = max((row.get("requested_bytes_per_s", row["effective_bytes_per_s"]) / row["source_share"]
                    for row in rows), default=float())
    lane_count = sum(row["lane_count"] for row in rows)
    result = {"lane_count": lane_count, "sources": rows, "bank_slot": rows[0].get("bank_slot"),
              "family": rows[0]["family"], "host": rows[0]["host"], "link": rows[0]["link"],
              "installed_bytes_per_s": installed, "effective_bytes_per_s": min(capacity, aggregate_rate)}
    for key in ("length_mm", "latency_ns"):
        result[key] = max(row[key] for row in rows)
    for key in ("area_mm2", "track_area_mm2", "idle_w"):
        result[key] = sum(row[key] for row in rows)
    result["energy_pj_per_bit"] = sum(row["source_share"] * row["energy_pj_per_bit"] for row in rows)
    if not lane_count:
        return result
    model = dict(models[0])
    for key in ("energy_pj_per_bit", "fixed_pj_per_bit", "switching_pj_per_toggle"):
        model[key] = sum(row["source_share"] * row.get("link_model", {}).get(key, 0.0) for row in rows)
    model.update(lanes=lane_count, lane_rate_gbps=aggregate_rate * 8 * model["wires_per_bit"] / (1e9 * lane_count),
                 latency_ns=result["latency_ns"], leakage_w_per_lane=result["idle_w"] / lane_count,
                 lane_area_um2=result["track_area_mm2"] * 1e6 / lane_count)
    result.update(bandwidth_bytes_per_s=aggregate_rate, link_model=model,
                  lane_pitch_um=max(row.get("lane_pitch_um", float()) for row in rows))
    return result


def bus_handoff_estimate(rows):
    """The charged rate-matched handoff budget of any placed bus branch, disclosed as a labeled estimate."""
    crossings = [plane["clock_crossing"] for row in rows for source in row.get("sources", (row,))
                 for plane in source.get("planes", (source,)) if "clock_crossing" in plane]
    if not crossings:
        return None
    worst = max(crossings, key=lambda crossing: crossing["latency_ns"])
    return {
        "classification": "design budget", "charged_ns": worst["latency_ns"],
        "receiving_cycles_per_end": worst["receiving_cycles_per_end"],
        "core_clock_ghz": worst["core_clock_ghz"], "bus_clock_ghz": worst["bus_clock_ghz"],
        "basis": ("Rate-matched handoff between the core and bus clocks, charged as the registered stages of the "
                  "placement handoff budget at each end with characterized flip-flop energy, area and leakage. "
                  f"{worst['source']}"),
        "physical_uncertainty": ("Valid and ready control, synchronizer implementation and clock phase relationship "
                                 "at each bus boundary are uncharacterized."),
    }


def aggregate_branches(rows, clocked):
    """Use a rank-level port for aggregate consumers and keep the constituent wire models."""
    installed = [row for row in rows if row["lane_count"]]
    if not installed:
        return None
    models = [row["link_model"] for row in installed]
    result = dict(models[0])
    lanes = sum(row["lane_count"] for row in rows)
    count = len(rows)
    clock = result["transfer_clock_ghz"]
    for key in ("energy_pj_per_bit", "fixed_pj_per_bit", "switching_pj_per_toggle"):
        result[key] = sum(row["link_model"][key] for row in installed) / count
    rate = min(row["bandwidth_bytes_per_s"] for row in installed) * count
    result.update(lanes=lanes, lane_rate_gbps=rate * 8 * result["wires_per_bit"] / (1e9 * lanes),
                  leakage_w_per_lane=sum(row["idle_w"] for row in installed) / lanes,
                  lane_area_um2=sum(row["track_area_mm2"] for row in installed) * 1e6 / lanes,
                  lane_pitch_um=max(row["lane_pitch_um"] for row in installed),
                  latency_ns=max(row["latency_ns"] for row in installed),
                  transfer_clock_ghz=clock if clocked else None, transfer_stripes=count if clocked else 1,
                  derived_from={**(result.get("derived_from") or {}), "length_mm": None},
                  assumptions={**result["assumptions"], "placement": "Slot-ordered characterized branches. "
                               "Aggregate rate is the ceiling for balanced traffic over installed slots."})
    result.pop("name", None)
    return result
