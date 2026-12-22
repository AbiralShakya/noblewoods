"""Compile and price a regular reticle mesh with explicit bank locality and routed traffic."""

from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, floor, isfinite, nextafter, sqrt, ulp
from operator import attrgetter, itemgetter

from vlsr.clock_domains import routing_clock
from vlsr.marginal_trace import Number, ceil_beat, maximum, minimum, tracing, unsupported
from vlsr.fabric_routes import controller_route
from vlsr.mappers.base import LevelTraffic
from vlsr.presets import tile_derivations as td
from vlsr.process_nodes import process_node


StitchPacket = tuple[tuple[int, int], tuple[tuple[int, int], ...], float]


def _node(point):
    return f"wafer_region_{point[0]}_{point[1]}"


def _neighbors(point):
    row, column = point
    return ((row, column - 1), (row, column + 1), (row - 1, column), (row + 1, column))


@lru_cache
def _mesh_parents(origin, reticles):
    active = set(reticles)
    if origin not in active:
        raise ValueError(f"stitch packet origin {_node(origin)} is outside the wafer reticles")
    parents = {origin: None}
    ready = deque([origin])
    while ready:
        current = ready.popleft()
        for destination in _neighbors(current):
            if destination in active and destination not in parents:
                parents[destination] = current
                ready.append(destination)
    return parents


def _routed_edges(origin, consumer, reticles):
    parents = _mesh_parents(origin, reticles)
    if consumer not in parents:
        raise ValueError(f"no stitch route from {_node(origin)} to {_node(consumer)}")
    reverse = []
    while consumer != origin:
        previous = parents[consumer]
        reverse.append((previous, consumer))
        consumer = previous
    return tuple(reversed(reverse))


def stitch_grid(cfg, die, reticle_area_mm2):
    """Place whole grid cells whose four corners fit within the usable wafer."""
    from vlsr.cost import default_cost_catalog
    from vlsr.fabric import _count, _keys

    _keys(cfg, ["rows", "columns", "lanes_per_direction", "length_mm", "source"], ["assumptions"])
    rows = _count(cfg["rows"], "system.wafer_stitch.rows")
    columns = _count(cfg["columns"], "system.wafer_stitch.columns")
    node = process_node(die["node"], f"hardware.dies.{die['name']}.node")
    scenario = node.require("cost_scenario_nm", "hardware.system.wafer_stitch")
    diameter = default_cost_catalog().wafers[scenario].usable_diameter_mm
    radius = diameter / 2
    area = die["area_mm2"] / (rows * columns)
    if area > reticle_area_mm2:
        raise ValueError(f"wafer region requires {area:g} mm², larger than the {reticle_area_mm2:g} mm² reticle allocation")
    side = sqrt(area)
    regions = []
    for row in range(rows):
        for column in range(columns):
            x = (column + 0.5 - columns / 2) * side
            y = (row + 0.5 - rows / 2) * side
            outer_corner_squared = (abs(x) + side / 2)**2 + (abs(y) + side / 2)**2
            if outer_corner_squared <= radius**2:
                regions.append(dict(row=row, column=column, center_x_mm=x, center_y_mm=y))
    nodes = tuple((region["row"], region["column"]) for region in regions)
    if len(nodes) <= 1 or len(_mesh_parents(nodes[0], nodes)) != len(nodes):
        raise ValueError("system.wafer_stitch requires a connected set of at least two whole reticles inside the usable wafer")
    row_counts = Counter(row for row, _ in nodes)
    column_counts = Counter(column for _, column in nodes)
    straight_edge = min(row_counts[min(row_counts)], row_counts[max(row_counts)],
                        column_counts[min(column_counts)], column_counts[max(column_counts)]) * side
    return {"rows": rows, "columns": columns, "regions": len(regions), "reticles": regions,
            "usable_wafer_diameter_mm": diameter, "region_side_mm": side, "area_mm2_per_region": area,
            "grid_envelope_area_mm2": die["area_mm2"], "active_area_mm2": area * len(regions),
            "outer_straight_edge_mm": straight_edge}


def compile_stitch(cfg, die, profile, topology, levels, grid):
    """Price linked directions and port stripes for physically placed reticles."""
    from vlsr.fabric import _count, _positive
    from vlsr.evaluate import BITS_PER_BYTE, HZ_PER_GHZ

    count = grid["regions"]
    area = grid["area_mm2_per_region"]
    lengths = _positive(cfg["length_mm"], "system.wafer_stitch.length_mm")
    lanes = _count(cfg["lanes_per_direction"], "system.wafer_stitch.lanes_per_direction")
    if not isinstance(cfg.get("assumptions") or {}, dict):
        raise ValueError("system.wafer_stitch.assumptions: expected a mapping of assumption names to values")
    tagged_area = Counter()
    for tier in levels:
        detail = topology[tier["name"]]
        if (tier["technology"] != "sram" or tier["location"] != "on_die"
                or detail["host"] != die["name"] or tier.get("staged_through")):
            raise ValueError("wafer-stitch mesh currently requires all tiers to be local SRAM without intermediary stages")
        if tier.get("kind") == "cache":
            tagged_area[detail["wafer_reticle"]] += tier["area_mm2"]
            continue
        banks = detail["bank_stripe_bytes"] * BITS_PER_BYTE / td.SRAM_WORD_BITS
        if banks % count or tier["capacity_bytes"] % count:
            raise ValueError(f"wafer tier {tier['name']!r} needs whole SRAM bank groups and equal capacity across {count} regions")
        detail["region_capacity_bytes"] = tier["capacity_bytes"] / count
        detail["banks_per_wafer_region"] = int(banks / count)
        detail["delivery"] = "reticle-local SRAM and physical stitch mesh for shared inputs"

    clock = routing_clock(profile)
    # Start with the library's characterized wire and endpoints. The established circuit
    # helper sizes its span at the compute clock. The design fixes the exact conductor allocation.
    process = process_node(die["node"], f"hardware.dies.{die['name']}.node")
    wire, per_route = controller_route("wafer_stitch", area, 1, clock, clock * HZ_PER_GHZ / BITS_PER_BYTE,
                                       route_length_mm=lengths, technology=process.wiring_technology)
    nodes = tuple((region["row"], region["column"]) for region in grid["reticles"])
    active = set(nodes)
    edges = [(origin, target) for origin in nodes for target in _neighbors(origin) if target in active]
    incoming_and_outgoing = Counter(point for edge in edges for point in edge)
    max_incident = max(incoming_and_outgoing.values())
    factor = lanes / per_route["lane_count"]
    per_direction_tracks = per_route["track_area_mm2"] * factor
    per_direction_cells = per_route["area_mm2"] * factor
    if lanes * per_route["lane_pitch_um"] * len(("send", "receive")) / 1000 > sqrt(area):
        raise ValueError("wafer stitch forward and reverse lanes exceed the region's shared boundary")
    if per_direction_tracks * max_incident > per_route["track_budget_mm2"]:
        raise ValueError("wafer stitch tracks exceed the upper-metal budget of an interior region")
    logic_and_sram = (profile["logic_area_estimate_mm2"] + sum(tier["area_mm2"] for tier in levels)) / count
    max_region_area = logic_and_sram + per_direction_cells * max_incident
    if tagged_area:
        striped_area = logic_and_sram - sum(tagged_area.values()) / count
        max_region_area = max(striped_area + tagged_area[node] + per_direction_cells * incoming_and_outgoing[node]
                              for node in nodes)
    if max_region_area > area:
        raise ValueError("SRAM, matrix and stitch endpoint cells exceed an interior wafer region's area")
    source = f"{cfg['source']} {per_route['source']}"
    wire.update(lanes=lanes, shared_directions=False, source=source,
                assumptions={**wire["assumptions"], **(cfg.get("assumptions") or {})})
    detail = {**grid, "region_stripe_bytes": count * td.SRAM_WORD_BITS / BITS_PER_BYTE,
              "gateway": _node(nodes[0]), "shared_directions": wire["shared_directions"],
              "length_mm": lengths, "lanes_per_direction": lanes, "directed_links": len(edges),
              "capacity_bytes_per_s_per_direction": per_route["capacity_bytes_per_s"] * factor,
              **({"lane_rate_gbps": per_route["lane_rate_gbps"]} if "routing_clock_ghz" in profile else {}),
              "track_area_mm2_per_direction": per_direction_tracks, "endpoint_area_mm2_per_direction": per_direction_cells,
              "endpoint_area_mm2_total": per_direction_cells * len(edges),
              "compute_banks_per_region": profile["array_count"] // count,
              "max_region_used_area_mm2": max_region_area,
              "source": source, "assumptions": wire["assumptions"],
              "locality": ("Persistent weights and KV are assigned to consuming bank groups in whole bank stripes. "
                           "Inputs shared by region-local operations are multicast on physical reticle links; "
                           "board collectives use an outer placed gateway reticle. The scalar evaluator models an "
                           "exploratory locality-conditioned schedule, not a compiled wafer program."),
              "schedule": ("Pipeline multicast flits across registered hops. Independent directions can be active "
                           "together, including at one router. A source waits for a conflict-free interval on "
                           "every direction in its tree. The model assumes concurrent directional forwarding; "
                           "a router implementation must validate its ports and arbitration.")}
    return wire, detail, [_node(n) for n in nodes]


@dataclass(frozen=True)
class StitchTransfer:
    """Scheduled stream time and occupied directed links at nominal clock."""

    seconds: float
    edge_usage: dict[tuple, tuple[float, float]]
    directed_hops: int = int()
    recipe: tuple | None = None
    serialization_s: float = float()
    first_receive_s: float | None = None

    def reprice(self, wafer):
        kind, first, second = self.recipe
        if kind == "packets":
            return wafer._schedule(first, ordered_ejection=second)
        if kind == "repeat":
            return first.reprice(wafer).repeated(second)
        return first.reprice(wafer).then(second.reprice(wafer))

    def no_earlier_than(self, other):
        """The later of two schedules of the same packets; both occupy the same edges for the same time."""
        later = max(self, other, key=attrgetter("seconds"))
        if later.first_receive_s is None:
            return later
        return replace(later, first_receive_s=maximum(self.first_receive_s, other.first_receive_s))

    def record_payloads(self, payloads, visited):
        if id(self) in visited:
            return
        visited.add(id(self))
        kind, first, second = self.recipe
        if kind == "packets":
            payloads.update(size for origin, consumers, size in first
                            if size and any(consumer != origin for consumer in consumers))
        else:
            first.record_payloads(payloads, visited)
            if kind == "sequence":
                second.record_payloads(payloads, visited)

    def repeated(self, calls):
        return StitchTransfer(self.seconds * calls,
                              {edge: (payload * calls, seconds * calls)
                               for edge, (payload, seconds) in self.edge_usage.items()},
                              self.directed_hops * calls,
                              ("repeat", self, calls) if self.recipe is not None else None,
                              self.serialization_s * calls, self.first_receive_s if calls else None)

    def then(self, successor):
        usage = dict(self.edge_usage)
        for edge, (payload, seconds) in successor.edge_usage.items():
            previous_payload, previous_seconds = usage.get(edge, (float(), float()))
            usage[edge] = previous_payload + payload, previous_seconds + seconds
        recipe = ("sequence", self, successor) if self.recipe is not None else None
        first_receive = self.first_receive_s
        if first_receive is None and successor.first_receive_s is not None:
            first_receive = self.seconds + successor.first_receive_s
        return StitchTransfer(self.seconds + successor.seconds, usage,
                              self.directed_hops + successor.directed_hops, recipe,
                              self.serialization_s + successor.serialization_s, first_receive)


@dataclass(frozen=True)
class StitchInputWaves:
    count: int
    first: StitchTransfer | None
    last: StitchTransfer | None
    batches: tuple[StitchTransfer, ...]


@dataclass(frozen=True)
class StitchPhaseTiming:
    first_input_receive_s: float | None
    first_input_complete_s: float | None
    last_input_receive_s: float | None
    last_input_complete_s: float | None
    mailbox_first_receive_s: float | None
    mailbox_complete_s: float | None
    service_s: float


@dataclass(frozen=True)
class MappedStitchPhase:
    inputs: StitchInputWaves
    mailbox: tuple[StitchTransfer, ...] = ()

    def timing(self, hw, logic, memory):
        from vlsr.clock_domains import ASYNC_FIFO, installed_crossing, stitch_carrier_windows, stitch_fifo_times

        receives = {}
        if hw.meta.get("_clock_bridges") and installed_crossing(hw) == ASYNC_FIFO:
            stitch_fifo_times(hw, (*self.inputs.batches, *self.mailbox), logic, memory, receives=receives)

        def received(transfer):
            first, complete = receives.get(id(transfer), (transfer.first_receive_s, transfer.seconds))
            return (None if first is None else first / memory), complete / memory

        def batch_timing(batches):
            first = None
            elapsed = float()
            for transfer in batches:
                windows = tuple(stitch_carrier_windows((transfer,))) if receives else ()
                for part, calls in windows or ((transfer, 1),):
                    arrival, complete = received(part)
                    if first is None and arrival is not None:
                        first = elapsed + arrival
                    elapsed += complete * calls
            return first, elapsed

        _, input_service = batch_timing(self.inputs.batches)
        mailbox_first, mailbox_service = batch_timing(self.mailbox)
        first_receive, first_complete = received(self.inputs.first) if self.inputs.first else (None, None)
        last_receive, last_complete = (None, None)
        if self.inputs.last:
            arrival, complete = received(self.inputs.last)
            last_receive = input_service - complete + arrival
            last_complete = input_service
        return StitchPhaseTiming(first_receive, first_complete, last_receive, last_complete,
                                 mailbox_first, mailbox_service if self.mailbox else None,
                                 input_service + mailbox_service)


@dataclass(frozen=True, slots=True)
class _LinkReservation:
    start: float
    stop: float
    last_packet: int
    stop_serialization: float


_RESERVATION_STOP = attrgetter("stop")


@lru_cache
def _tree_depths(origin, consumers, reticles):
    branches = [_routed_edges(origin, consumer, reticles) for consumer in consumers]
    depths = {edge: depth for branch in branches for depth, edge in enumerate(branch)}
    return tuple(sorted(depths.items())), max(map(len, branches), default=int())


@lru_cache
def _first_sink_hops(origin, consumers, reticles):
    return min(len(_routed_edges(origin, consumer, reticles)) for consumer in consumers if consumer != origin)


@dataclass(frozen=True)
class CacheLayout:
    """Fixed resident key slots for the KV heads of one backing tensor."""

    heads: int
    keys: int
    block_keys: int
    row_bytes: float

    def owner(self, head, key, regions):
        return (key // self.block_keys * self.heads + head) % regions


@dataclass(frozen=True)
class CacheAppend:
    tensor: str
    tier: str
    spans: tuple
    row_bytes: int
    heads_per_sequence: int


class WaferTraffic:
    """Per-rank mesh with pipelined streams and explicit consumer regions."""

    name = "wafer_stitch"

    def __init__(self, hw, *, retain_packets=False):
        from vlsr.evaluate import BITS_PER_BYTE, NS, PJ

        self.retain_packets = retain_packets

        meta = hw.meta["fabric"]["wafer_stitch"]
        self.nodes = [(region["row"], region["column"]) for region in meta["reticles"]]
        self.cache_granule = meta["region_stripe_bytes"] / len(self.nodes)
        self.cache_layouts = {}
        self.link = hw.link(self.name)
        router = self.link.router_pipeline
        self.period_s = NS / router["clock_ghz"] if router else 0.0
        self.undelayed_latency_s = None  # the hop before an estimate range's added router cycles
        if router:
            wire_cycles = self.link.latency_ns * NS / self.period_s
            capture_cycles = max(1, ceil(wire_cycles - ulp(wire_cycles)))
            self.latency_s = (router["cycles"] + capture_cycles) * self.period_s
            _, added_cycles = hw.meta.get("range_wafer_router", (None, 0))
            if added_cycles:
                self.undelayed_latency_s = (router["cycles"] - added_cycles + capture_cycles) * self.period_s
        else:
            self.latency_s = self.link.latency_ns * NS
        self.energy_j_per_byte = self.link.energy_pj_per_bit * BITS_PER_BYTE * PJ
        self.bandwidth = self.link.bandwidth_bytes_per_s
        self.idle_w = self.link.leakage_w_per_lane * self.link.lanes * meta["directed_links"]
        self.totals = {}

    def place_cache(self, groups, records, *, operations=(), resident_copies=None):
        """Resolve one backing address layout per tensor and charge each owner."""
        from vlsr.mappers.attention import bind_attention

        layouts, ambiguous, typed_reads = {}, set(), set()
        regions = len(self.nodes)
        for ops in groups:
            bound = bind_attention(ops)
            if bound is None:
                continue
            operands, widths = bound
            qk, _, pv = ops[-3:]
            tensors = {a.tensor.name: a.tensor for op in (qk, pv) for a in op.accesses if a.tensor.cls == "kv_cache"}
            rows = defaultdict(float)
            for role, op, elements in (("K", qk, qk.k), ("V", pv, pv.n)):
                if operands[role] in tensors:
                    rows[operands[role]] += elements * widths[role] / 8
                    typed_reads.add((op.name, operands[role]))
            for name, row_bytes in rows.items():
                keys = ceil(tensors[name].bytes / (qk.count * row_bytes))
                block = ceil(keys / max(1, regions // qk.count))
                layout = CacheLayout(qk.count, keys, block, row_bytes)
                if name in layouts and layouts[name] != layout:
                    ambiguous.add(name)
                layouts[name] = layout
        # An untyped reader can address the same tensor through a different
        # view. Keep that backing striped for every consumer in the program.
        ambiguous.update(a.tensor.name for op in operations for a in op.accesses
                         if a.read_bytes and a.tensor.name in layouts and (op.name, a.tensor.name) not in typed_reads)
        self.cache_layouts = {name: layout for name, layout in layouts.items() if name not in ambiguous}

        placed = []
        resident = defaultdict(lambda: [float()] * regions)
        for record in records:
            layout = self.cache_layouts.get(record.tensor)
            if layout is None:
                pieces = [record.charged_bytes / regions] * regions
            else:
                pieces = [float()] * regions
                for head in range(layout.heads):
                    for first in range(0, layout.keys, layout.block_keys):
                        owner = layout.owner(head, first, regions)
                        pieces[owner] += min(layout.block_keys, layout.keys - first) * layout.row_bytes
                pieces = [ceil(amount / self.cache_granule) * self.cache_granule for amount in pieces]
                if resident_copies and record.tensor in resident_copies:
                    pieces = [amount * resident_copies[record.tensor] for amount in pieces]
                logical = record.logical_bytes if record.logical_bytes is not None else record.bytes
                if resident_copies and record.tensor in resident_copies:
                    logical *= resident_copies[record.tensor]
                total = sum(pieces)
                record = replace(record, bytes=total, logical_bytes=logical if logical != total else None,
                                 region_bytes=tuple(pieces))
            for region, amount in enumerate(pieces):
                resident[record.level][region] += amount
            placed.append(record)
        return placed, resident

    def _schedule(self, messages, *, ordered_ejection=False):
        recipe = ("packets", messages, ordered_ejection) if self.retain_packets else None
        route = self.period_s, self.latency_s, self.bandwidth
        if (not tracing() and all(type(value) in (int, float) for value in route)
                and all(type(payload) in (int, float) for _, _, payload in messages)):
            transfer = self._with_added_delay(lambda latency: self._physical_schedule(
                tuple(self.nodes), self.period_s, latency, self.bandwidth, messages, ordered_ejection))
            return replace(transfer, edge_usage=transfer.edge_usage.copy(), recipe=recipe)
        transfer = self._schedule_links(messages, ordered_ejection=ordered_ejection)
        return replace(transfer, recipe=recipe) if self.retain_packets else transfer

    def _with_added_delay(self, schedule):
        """Price added router cycles without crediting them for a shorter schedule.

        First-fit reservation is not monotonic in the hop: a longer one shifts
        which packets conflict and can let the same packets finish sooner. The
        added cycles are a cost, so they never beat the schedule without them.
        """
        transfer = schedule(self.latency_s)
        if self.undelayed_latency_s is None:
            return transfer
        return transfer.no_earlier_than(schedule(self.undelayed_latency_s))

    def packet_duration(self, payload):
        return self._packet_duration(payload, self.bandwidth, self.period_s)

    @staticmethod
    def _packet_duration(payload, bandwidth, period):
        duration = payload / bandwidth / (period or 1.0)
        return max(1, ceil_beat(duration)) if period else duration

    @staticmethod
    @lru_cache(maxsize=512)
    def _physical_schedule(nodes, period, latency, bandwidth, messages, ordered_ejection):
        # Temperature trials rebuild the evaluator. When the routed link's
        # service is identical they can reuse its exact packet reservations.
        return WaferTraffic._reserve_links(
            nodes, period, latency, messages, lambda payload: WaferTraffic._packet_duration(payload, bandwidth, period),
            ordered_ejection=ordered_ejection,
        )

    def tagged_requests(self, endpoint, *, lookup, reads, writes, fills, drains, line, command):
        """Serialize independent tagged visits over the longest installed path to the island."""
        endpoint = tuple(endpoint)
        nodes = tuple(self.nodes)
        peer = max(nodes, key=lambda node: len(_routed_edges(node, endpoint, nodes)))
        read_response = self._schedule(((endpoint, (peer,), line),))
        write_request = self._schedule(((peer, (endpoint,), line),))
        command_request = self._schedule(((peer, (endpoint,), command),))
        command_response = self._schedule(((endpoint, (peer,), command),))
        return (command_request.repeated(lookup).then(read_response.repeated(reads))
                .then(write_request.repeated(writes)).then(command_response.repeated(fills + drains))
                .then(write_request.repeated(fills)).then(read_response.repeated(drains)))

    def _schedule_links(self, messages, on_wait=None, *, ordered_ejection=False, crossing_timing=None):
        return self._with_added_delay(lambda latency: WaferTraffic._reserve_links(
            tuple(self.nodes), self.period_s, latency, messages, self.packet_duration,
            on_wait, ordered_ejection=ordered_ejection, crossing_timing=crossing_timing,
        ))

    @staticmethod
    def _reserve_links(reticles, period, latency, messages, packet_duration, on_wait=None, *,
                       ordered_ejection=False, crossing_timing=None):
        """Reserve cut-through trees without reserving an entire router."""
        reservations = defaultdict(list)
        edge_usage = {}
        directed_hops = 0
        elapsed = float()
        serialization = float()
        receiver_ready = float()
        receiver_serialization = float()
        first_receive = None
        previous_record = None
        tick = period or 1.0
        hop = round(latency / tick) if period else latency
        for packet, (origin, consumers, payload) in enumerate(messages):
            tree, hops = _tree_depths(origin, consumers, reticles)
            if not tree or not payload:
                continue
            directed_hops += len(tree)
            duration = packet_duration(payload)
            if period:
                drain = duration - 1
            else:
                drain = duration
            arrival = hops * hop
            offsets = tuple((edge, depth * hop) for edge, depth in tree)
            if crossing_timing is not None:
                occupied, arrival, offsets, first_arrival = crossing_timing(origin, consumers, payload, tree,
                                                                          duration, hop)
                drain += occupied - duration
                duration = occupied
            else:
                first_arrival = _first_sink_hops(origin, consumers, reticles) * hop
            ports = tuple((edge, offset, reservations[edge]) for edge, offset in offsets)
            launch = float()
            launch_serialization = float()
            if ordered_ejection:
                launch = max(launch, receiver_ready - arrival)
                if launch:
                    launch_serialization = receiver_serialization
                    if on_wait is not None:
                        on_wait(packet, previous_record, None, 0.0, launch * tick)
            while True:
                blocker = None
                release = launch
                for edge, offset, busy in ports:
                    start = launch + offset
                    index = bisect_right(busy, start, key=_RESERVATION_STOP)
                    if index == len(busy) or busy[index].start >= start + duration:
                        continue
                    interval = busy[index]
                    available = interval.stop - offset
                    if available <= launch:
                        if isinstance(launch, Number) and not launch.constant:
                            unsupported("wafer gap repair advances to the next floating-point time")
                        available = nextafter(launch, float("inf"))
                    if available > release:
                        release, blocker = available, (edge, interval)
                if blocker is None:
                    break
                if on_wait is not None:
                    edge, interval = blocker
                    on_wait(packet, interval.last_packet, edge, launch * tick, release * tick)
                launch = release
                launch_serialization = blocker[1].stop_serialization
            received = launch + first_arrival
            first_receive = received if first_receive is None else minimum(first_receive, received)
            # Keep the serialization on the same path that determined completion.
            # Its launch inherits the serialization of the blocking packet, and
            # edge offsets and receiver flight affect elapsed time independently.
            elapsed, serialization = max((elapsed, serialization),
                                         (launch + arrival + drain, launch_serialization + drain),
                                         key=itemgetter(0))
            if ordered_ejection:
                receiver_ready = launch + arrival + duration
                receiver_serialization = launch_serialization + duration
                previous_record = packet
            for edge, offset, busy in ports:
                start = launch + offset
                stop = start + duration
                index = bisect_right(busy, start, key=_RESERVATION_STOP)
                first, last, owner = index, index, packet
                stop_serialization = launch_serialization + duration
                if first and busy[first - 1].stop == start:
                    first -= 1
                    start = busy[first].start
                if last < len(busy) and busy[last].start == stop:
                    stop, owner = busy[last].stop, busy[last].last_packet
                    stop_serialization = busy[last].stop_serialization
                    last += 1
                busy[first:last] = [_LinkReservation(start, stop, owner, stop_serialization)]
                old_payload, old_seconds = edge_usage.get(edge, (float(), float()))
                edge_usage[edge] = old_payload + payload, old_seconds + duration * tick
        return StitchTransfer(elapsed * tick, edge_usage, directed_hops, serialization_s=serialization * tick,
                              first_receive_s=None if first_receive is None else first_receive * tick)

    def _striped_messages(self, streams):
        return tuple((origin, consumers, payload / len(self.nodes))
                     for consumers, payload in streams for origin in self.nodes if payload)

    def collective(self, payload):
        """Use the corner gateway, gathering then returning the region stripes."""
        gateway = self.nodes[0]
        stripe = payload / len(self.nodes)
        entries = tuple((owner, (gateway,), stripe) for owner in self.nodes)
        exits = tuple((gateway, (owner,), stripe) for owner in self.nodes)
        return self._schedule(entries).then(self._schedule(exits))

    def multicast(self, payload):
        return self._schedule(self._striped_messages(((tuple(self.nodes), payload),)))

    @lru_cache
    def _bank_wave_packets(self, runs, shared_roles, first_bank=0):
        shared, private = defaultdict(set), defaultdict(float)
        slot = first_bank
        for reads, repetitions in runs:
            for bank in range(slot, slot + repetitions):
                node = self.nodes[bank % len(self.nodes)]
                for role, amount in reads:
                    if role in shared_roles:
                        shared[role, amount].add(node)
                    else:
                        private[node] += amount
            slot += repetitions
        streams = [(tuple(sorted(destinations)), amount)
                   for (_, amount), destinations in shared.items()]
        streams.extend(((destination,), bytes_) for destination, bytes_ in private.items())
        return self._striped_messages(tuple(streams))

    def _mapped_runs(self, panels, banks, roles):
        pending = []
        occupied = 0
        for panel in panels:
            reads = tuple(sorted((role, amount) for role, amount in panel.resident_reads.items()
                                 if role in roles and amount))
            repeats = panel.repetitions
            if occupied:
                added = min(banks - occupied, repeats)
                if added:
                    pending.append((reads, added))
                occupied += added
                repeats -= added
                if occupied == banks:
                    yield tuple(pending), 1
                    pending.clear()
                    occupied = 0
            whole, tail = divmod(repeats, banks)
            if whole:
                yield ((reads, banks),), whole
            if tail:
                pending = [(reads, tail)]
                occupied = tail
        if pending:
            yield tuple(pending), 1

    def mapped_inputs(self, panels, banks, roles, shared_roles, extra_packets=None):
        """Schedule all input reads independently within their bank wave."""
        yield from self.mapped_input_waves(panels, banks, roles, shared_roles, extra_packets).batches

    def mapped_input_waves(self, panels, banks, roles, shared_roles, extra_packets=None, *, first_bank=0):
        """Keep the boundary waves alongside the compressed packet batches."""
        waves = Counter()
        first = last = None
        wave = 0
        for runs, repetitions in self._mapped_runs(panels, banks, roles):
            packets = self._bank_wave_packets(runs, shared_roles, first_bank)
            if not extra_packets:
                if first is None:
                    first = packets
                last = packets
                waves[packets] += repetitions
                wave += repetitions
                continue
            for _ in range(repetitions):
                last = packets + extra_packets.get(wave, ())
                if first is None:
                    first = last
                waves[last] += 1
                wave += 1
        if extra_packets and any(index < 0 or index >= wave for index in extra_packets):
            raise ValueError("stitch input packets refer to a bank wave outside the mapped phase")
        boundaries = {}
        batches = []
        for packets, calls in waves.items():
            schedule = self._schedule(packets)
            if schedule.edge_usage:
                batches.append(schedule.repeated(calls))
                if packets == first or packets == last:
                    boundaries[packets] = schedule
        return StitchInputWaves(wave, boundaries.get(first), boundaries.get(last), tuple(batches))

    def cache_append(self, op, homes):
        from vlsr.ir import FORMAT_BITS

        if op.vector_schedule != "row_copy":
            return None
        outputs = [binding for binding in op.vector_accesses if binding.direction == "write"]
        if len(outputs) != 1:
            return None
        output, = outputs
        access = op.accesses[output.index]
        level = homes[access.tensor.name]
        layout = self.cache_layouts.get(access.tensor.name)
        if layout is None or level.technology != "sram":
            return None
        if any(a.read_bytes and a.tensor.name in self.cache_layouts for a in op.accesses):
            return None
        width = output.values_per_index * FORMAT_BITS[access.tensor.fmt] / 8
        if not width.is_integer() or width <= 0 or width % layout.row_bytes:
            return None
        heads = int(width // layout.row_bytes)
        if layout.heads % heads or access.tensor.bytes != layout.heads * layout.keys * layout.row_bytes:
            return None
        spans = output.byte_ranges(op.m * op.count, width)
        if any(start % width or size % width or start + size > access.tensor.bytes for start, size in spans):
            return None
        return CacheAppend(access.tensor.name, level.name, spans, int(width), heads)

    def mapped_cache_append(self, panels, banks, append):
        """Route complete cache rows from their writers to the attention owners."""
        layout = self.cache_layouts[append.tensor]
        regions = len(self.nodes)
        rows = iter(index for start, size in append.spans
                    for index in range(int(start // append.row_bytes), int((start + size) // append.row_bytes)))
        totals = Counter()
        pending = Counter()
        packets = []
        waves = Counter()
        peak_bytes = float()
        slot = 0
        for panel in panels:
            for _ in range(panel.repetitions):
                origin = self.nodes[slot % regions]
                for _ in range(panel.rows):
                    sequence, key = divmod(next(rows), layout.keys)
                    for head in range(sequence * append.heads_per_sequence, (sequence + 1) * append.heads_per_sequence):
                        owner = layout.owner(head, key, regions)
                        pending[owner] += layout.row_bytes
                        packets.append((origin, (self.nodes[owner],), layout.row_bytes))
                slot += 1
                if slot == banks:
                    waves[tuple(packets)] += 1
                    peak_bytes += max(pending.values())
                    totals.update(pending)
                    packets.clear()
                    pending.clear()
                    slot = 0
        if pending:
            waves[tuple(packets)] += 1
            peak_bytes += max(pending.values())
            totals.update(pending)
        if next(rows, None) is not None:
            raise ValueError("cache append panels do not cover every placed output row")
        return tuple(self._schedule(messages).repeated(count) for messages, count in waves.items()), totals, peak_bytes

    def mapped_outputs(self, panels, banks, *, local=()):
        """Return mapped panel outputs to the uniformly striped backing tier."""
        writes = [replace(panel, resident_reads={name: traffic.write_bytes
                           for tier in panel.operand_traffic_by_level.values() for name, traffic in tier.items()
                           if traffic.write_bytes and name not in local}) for panel in panels]
        roles = {name for panel in writes for name in panel.resident_reads}
        waves = Counter()
        for runs, repetitions in self._mapped_runs(writes, banks, roles):
            slot = 0
            packets = []
            for demands, count in runs:
                for bank in range(slot, slot + count):
                    source = self.nodes[bank % len(self.nodes)]
                    amount = sum(size for _, size in demands)
                    packets.extend((source, (dest,), amount / len(self.nodes)) for dest in self.nodes if amount)
                slot += count
            waves[tuple(packets)] += repetitions
        for packets, calls in waves.items():
            transfer = self._schedule(packets)
            if transfer.edge_usage:
                yield transfer.repeated(calls)

    def split_query_delivery(self, plan, banks):
        """Multicast a single backing query slice to each cohort's KV workers."""
        waves = defaultdict(lambda: defaultdict(set))
        slot = 0
        for block, panel in zip(plan.attention_schedule.blocks, plan.panel_phases[0], strict=True):
            amount = panel.resident_reads.get("Q", float())
            tier = next((tier for tier, accesses in panel.operand_traffic_by_level.items()
                         if "Q" in accesses and accesses["Q"].read_bytes), None)
            for cohort in range(panel.repetitions):
                wave, bank = divmod(slot, banks)
                slot += 1
                if amount and tier is not None:
                    node = self.nodes[bank % len(self.nodes)]
                    waves[wave][block.query_start, block.query_stop, cohort, tier, amount].add(node)
        packets = {}
        sources = defaultdict(lambda: defaultdict(dict))
        regions = len(self.nodes)
        for wave, streams in waves.items():
            deliveries = []
            for (*_, tier, amount), destinations in streams.items():
                deliveries.append((tuple(sorted(destinations)), amount))
                for region in range(regions):
                    tensors = sources[tier][wave].setdefault(region, {})
                    item = tensors.setdefault(plan.operands["Q"], LevelTraffic())
                    item.read_bytes += amount / regions
            packets[wave] = self._striped_messages(deliveries)
        return packets, sources

    def cache_delivery(self, plan, banks):
        """Route previously placed cache blocks to the scheduled query banks.

        Each KV head uses a fixed set of reticles. Within a head, adjacent
        key slots occupy one reticle block. The allocated tensor extent,
        head count and mesh determine this placement before a plan is chosen.
        """
        attention = plan.attention_schedule
        if attention is None:
            return {}, {}
        roles = {role: self.cache_layouts[plan.operands[role]]
                 for role in attention.cache_row_bytes if plan.operands[role] in self.cache_layouts}
        if not roles:
            return {}, {}
        cohorts = attention.query_heads_per_kv // plan.tile["head"]
        n_regions = len(self.nodes)
        packets = defaultdict(lambda: defaultdict(set))
        sources = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        slot = 0
        producers = plan.panel_phases[0] if plan.panel_phases else plan.panels
        for block_index, (block, panel) in enumerate(zip(attention.blocks, producers, strict=True)):
            fragments = [(part.key_start, part.key_stop) for part in block.online_tiles]
            intervals = fragments or [(block.key_start, block.key_stop)]
            positions = sum(end - start for start, end in intervals)
            levels = {role: tier for tier, operands in panel.operand_traffic_by_level.items()
                      for role in roles if role in operands and operands[role].read_bytes}
            for replica in range(panel.repetitions):
                wave, bank = divmod(slot, banks)
                slot += 1
                reader = self.nodes[bank % n_regions]
                head = replica // cohorts
                for role, tier in levels.items():
                    layout = roles[role]
                    capacity, extent = layout.keys, layout.block_keys
                    bytes_per_key = panel.resident_reads[role] / positions
                    for index, (start, end) in enumerate(intervals):
                        cursor = start + attention.key_offset
                        stop = end + attention.key_offset
                        while cursor < stop:
                            key = cursor % capacity
                            stripe = key // extent
                            size = min(stop - cursor, min(capacity, (stripe + 1) * extent) - key)
                            owner = layout.owner(head, key, n_regions)
                            amount = size * bytes_per_key
                            packet = block_index, index, tier, role, head, cursor, owner, amount
                            receivers = packets[wave][packet]
                            if not receivers:
                                traffic = sources[tier][wave][owner].setdefault(plan.operands[role], LevelTraffic())
                                traffic.read_bytes += amount
                            receivers.add(reader)
                            cursor += size
        return {wave: tuple((self.nodes[owner], tuple(sorted(receivers)), amount)
                            for (*_, owner, amount), receivers in streams.items())
                for wave, streams in packets.items()}, sources

    def _mailbox_streams(self, plan, banks):
        exchange = plan.mailbox_tier
        workers, *consumers = plan.panel_phases
        writes = tuple(
            (panel, {role: panel.operand_traffic_by_level[exchange].get(role, LevelTraffic()).write_bytes
                     for role in plan.exchange_operands})
            for panel in workers
        )
        reads = Counter()
        for (coordinator,) in consumers:
            reads.update({role: traffic.read_bytes for role, traffic in
                          coordinator.operand_traffic_by_level[exchange].items() if traffic.read_bytes})
        totals = {role: sum(payload[role] * panel.repetitions for panel, payload in writes)
                  for role in plan.exchange_operands}
        passes = {role: reads[role] / totals[role] for role in plan.exchange_operands if totals[role]}
        if any(not repeats.is_integer() for repeats in passes.values()):
            raise ValueError("wafer mailbox must read complete producer slices")
        scans = tuple(((role,), int(repeats)) for role, repeats in passes.items())
        if plan.exchange_scans:
            if Counter(role for scan in plan.exchange_scans for role in scan) != Counter(passes):
                raise ValueError("wafer mailbox scan order does not account for every read")
            scans = tuple((scan, 1) for scan in plan.exchange_scans)
        for roles, repetitions in scans:
            messages = []
            slot = 0
            for panel, payload in writes:
                for bank in range(slot, slot + panel.repetitions):
                    node = self.nodes[bank % banks % len(self.nodes)]
                    messages.append((node, tuple(payload[role] for role in roles)))
                slot += panel.repetitions
            yield roles, tuple(messages), repetitions

    def mailbox(self, plan, banks):
        """Read producer slices into the coordinator's single record slot in scan order."""
        for _, messages, repeats in self._mailbox_streams(plan, banks):
            transfers = tuple((node, (self.nodes[0],), sum(payload)) for node, payload in messages)
            yield self._schedule(transfers, ordered_ejection=True).repeated(repeats)

    def mailbox_source_accesses(self, plan, banks, phase=None):
        """Aggregate the charged SRAM reads at each producer reticle."""
        by_node = defaultdict(dict)
        for index, (roles, messages, repeats) in enumerate(self._mailbox_streams(plan, banks), 1):
            if plan.exchange_scans and phase is not None and phase != index:
                continue
            for origin, amounts in messages:
                for role, amount in zip(roles, amounts):
                    traffic = by_node[origin].setdefault(plan.operands[role], LevelTraffic())
                    traffic.read_bytes += amount * repeats
        return {index: by_node[node] for index, node in enumerate(self.nodes) if node in by_node}

    def energy(self, schedule):
        return sum(payload for payload, _ in schedule.edge_usage.values()) * self.energy_j_per_byte

    def record(self, schedule, time_scale, *, totals=None):
        totals = self.totals if totals is None else totals
        for edge, (payload, occupied) in schedule.edge_usage.items():
            old_payload, old_seconds = totals.get(edge, (float(), float()))
            totals[edge] = old_payload + payload, old_seconds + occupied * time_scale

    def path_costs(self, *, totals=None):
        paths = {}
        for (left, right), (payload, occupied) in (self.totals if totals is None else totals).items():
            src, dst = _node(left), _node(right)
            paths[f"wafer_stitch:{src}:{dst}"] = {
                "kind": "stitch", "from": src, "to": dst, "wire_bytes": payload, "seconds": occupied,
                "nominal_floor_seconds": payload / self.bandwidth,
                "energy_j": payload * self.energy_j_per_byte,
                "time_scope": "per rank path occupancy across the evaluated step",
            }
        return paths
