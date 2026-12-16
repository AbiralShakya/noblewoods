"""Deterministic routes and store-and-forward waves for package collectives."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from math import ceil, prod

from noblewoods.backends import _register_native_collective
from noblewoods.evaluate import BITS_PER_BYTE, HZ_PER_GHZ, NS, PJ
from noblewoods.ir import Access, Parallelism, format_bytes
from noblewoods.mappers.base import EvaluationError
from noblewoods.network_levels import FIELD, effective_endpoint


BACKEND = "package_network"
DEFAULT_PARALLELISM = Parallelism()


class CollectiveFeasibilityError(EvaluationError):
    """A collective whose requested policies cannot produce a schedule."""

    def __init__(self, field, ineligible):
        self.schedule = {"status": "infeasible", "field": field, "ineligible": ineligible}
        why = ", ".join(f"{name}: {reason}" for name, reason in ineligible.items())
        super().__init__(f"{field}: no feasible package-network collective policy ({why})")


@dataclass(frozen=True)
class Port:
    name: str
    rate: float
    latency: float
    energy: float
    shared: bool = False
    wire: bool = True
    switch: bool = False
    role: str = "wire"
    payload_ratio: float = field(default_factory=lambda: float(True))


@dataclass
class LevelCost:
    name: str
    seconds: float = field(default_factory=float)
    wire_bytes: float = field(default_factory=float)
    energy_j: float = field(default_factory=float)
    switch_energy_j: float = field(default_factory=float)
    endpoint_work_j: float = field(default_factory=float)
    rank_wire_energy: Counter = field(default_factory=Counter)
    rank_work_energy: Counter = field(default_factory=Counter)
    physical_switch_energy: Counter = field(default_factory=Counter)
    max_resource_load_seconds: float = field(default_factory=float)
    peak_wire_bytes: float = field(default_factory=float)
    route_seconds: float = field(default_factory=float)
    resource_times: dict = field(default_factory=dict)
    resource_bytes: Counter = field(default_factory=Counter)
    endpoint_accesses: Counter = field(default_factory=Counter)


class BufferCapacityError(EvaluationError):
    pass


def channel(link, ratio):
    energy = link.energy_pj_per_bit
    if link.fixed_pj_per_bit is not None and link.switching_pj_per_toggle is not None:
        energy = link.fixed_pj_per_bit + link.activity * link.switching_pj_per_toggle
    if not link.bandwidth_bytes_per_s or link.latency_ns is None or energy is None:
        raise EvaluationError(f"links.{link.name}: give per-direction bandwidth, link latency and link energy")
    return Port(link.name, link.bandwidth_bytes_per_s, link.latency_ns * NS, energy, link.shared_directions,
                payload_ratio=ratio)


class Routes:
    def __init__(self, levels, links, endpoint=None, *, trace=False):
        self.levels = levels
        self.endpoint = endpoint
        self.trace = [] if trace else None
        self.buffer_peaks = Counter()
        self.ports = {}
        for level in levels:
            self.ports[level.link] = channel(links[level.link], level.payload_ratio)
            if level.uplink:
                self.ports[level.uplink] = channel(links[level.uplink], level.uplink_payload_ratio)
            if switch := level.switch:
                for role, tier in (("leaf", switch), ("spine", level.spine or switch)):
                    self.ports[level.name, role] = Port(
                        level.link, tier.forwarding_gbps * HZ_PER_GHZ / BITS_PER_BYTE,
                        tier.latency_ns * NS, tier.energy_pj_per_bit, shared=True, wire=False, switch=True, role=role)

    def direct(self, level, source, target):
        port = self.ports[level.link]
        if level.topology == "fully_connected":
            yield self.edge(port, source, target)
            return
        origin = source
        for axis, length in enumerate(level.dims):
            stride = level.stripes * prod(level.dims[:axis])
            start, end = source // stride % length, target // stride % length
            forward = (end - start) % length
            delta = end - start if level.topology == "mesh2d" else (forward if forward <= length - forward else forward - length)
            direction = 1 if delta > 0 else -1
            for _ in range(abs(delta)):
                if self.endpoint and source != origin:
                    yield self.endpoint_port(level), source  # store
                    yield self.endpoint_port(level), source  # forward
                neighbor = (start + direction) % length
                next_rank = source + (neighbor - start) * stride
                yield self.edge(port, source, next_rank)
                source, start = next_rank, neighbor

    def switched(self, level, source, target, *, spine):
        access = self.ports[level.link]
        fabric = self.ports[level.name, "leaf"]
        parent = source // level.endpoints
        source_leaf = (parent, "leaf", source % level.endpoints // (level.leaf_children * level.stripes)
                       if level.uplink else 0)
        target_leaf = (parent, "leaf", target % level.endpoints // (level.leaf_children * level.stripes)
                       if level.uplink else 0)
        yield self.edge(access, (source,), source_leaf)
        yield fabric, source_leaf
        if source_leaf != target_leaf:
            uplink = self.ports[level.uplink]
            spine_node = (parent, "spine", spine % level.uplinks)
            yield self.edge(uplink, source_leaf, spine_node)
            yield self.ports[level.name, "spine"], spine_node
            yield self.edge(uplink, spine_node, target_leaf)
            yield fabric, target_leaf
        yield self.edge(access, target_leaf, (target,))

    @staticmethod
    def edge(port, source, target):
        return port, tuple(sorted((source, target))) if port.shared else (source, target)

    def endpoint_port(self, level):
        return Port(level.link, self.endpoint.io_gbps * HZ_PER_GHZ / BITS_PER_BYTE,
                    0.0, self.endpoint.io_pj_per_bit, shared=True, wire=False, role="endpoint")

    def path(self, source, target):
        """Route by changing coordinates from the innermost level outwards."""
        for level in self.levels:
            stride = level.stripes
            offset = (target // stride % level.children - source // stride % level.children) * stride
            if offset:
                peer = source + offset
                hops = (self.switched(level, source, peer, spine=source) if level.switch else
                        self.direct(level, source, peer))
                yield level, source, peer, hops
                source = peer

    def wave(self, messages, repeats, ranks, costs, *, reduction_bytes=None):
        """Advance by ordered hops and serialize all demand on each resource."""
        waves = defaultdict(Counter)
        reservations = []
        flights = Counter()
        peaks = Counter()
        packets = [] if self.trace is not None else None
        endpoint = self.endpoint
        storage = endpoint.total_window_storage if endpoint else None
        storage_accesses = Counter()
        for source, target, size in messages:
            if not size:
                continue
            path = list(self.path(source, target))
            packet_hops = []
            residency = {}
            for index, (level, sender, receiver, route) in enumerate(path):
                hops = list(route)
                if endpoint:
                    host = self.endpoint_port(level)
                    hops.insert(0, (host, sender))
                    hops.append((host, receiver))
                    if storage:
                        word_bytes, _, _ = storage
                        words, remainder = divmod(size, word_bytes)
                        if remainder:
                            raise EvaluationError("hardware.system.network_endpoint.buffer_tier: "
                                                  "total-window SRAM requires whole-word transport packets")
                        storage_accesses[level.link, sender, "read"] += words * repeats
                        storage_accesses[level.link, receiver, "write"] += words * repeats
                        # Every intermediate endpoint stores and forwards the packet.
                        intermediate = [rank for port, rank in hops[1:-1] if port.role == "endpoint"]
                        for rank in intermediate[::2]:
                            storage_accesses[level.link, rank, "write"] += words * repeats
                            storage_accesses[level.link, rank, "read"] += words * repeats
                    if reduction_bytes and index == len(path) - 1:
                        add = Port(level.link, endpoint.add_gops * HZ_PER_GHZ * reduction_bytes,
                                   0.0, endpoint.add_pj / (BITS_PER_BYTE * reduction_bytes), wire=False, role="add")
                        hops.append((add, receiver))
                flight = 0.0
                for step, hop in enumerate(hops):
                    port, resource = hop
                    waves[level, step][hop] += size
                    flight += port.latency + size / port.rate
                    if port.switch or not port.wire:
                        role = port.role if port.switch else "endpoint"
                        key = (level.name if port.switch else "", role, resource)
                        start = level.stripes, max(step - 1, 0)
                        stop = level.stripes, min(step + 1, len(hops) - 1)
                        span = residency.setdefault(key, [start, stop])
                        span[1] = max(span[1], stop)
                    if packets is not None:
                        packet_hops.append({"level": level.name, "stage": step, "link": port.name,
                                            "resource": resource, "role": port.role})
                flights[level.link] = max(flights[level.link], flight)
            reservations.extend((key, start, stop, size) for key, (start, stop) in residency.items())
            if packets is not None:
                packets.append({"source": source, "destination": target, "payload_bytes": size, "hops": packet_hops})
        ordered = sorted(waves, key=lambda item: (item[0].stripes, item[1]))
        tick = {(level.stripes, step): i for i, (level, step) in enumerate(ordered)}
        events = defaultdict(Counter)
        for key, start, stop, size in reservations:
            events[key][tick[start]] += size
            events[key][tick[stop] + 1] -= size
        by_name = {level.name: level for level in self.levels}
        for (level, role, resource), times in events.items():
            live = float()
            key = level, role, resource
            for time in sorted(times):
                live += times[time]
                peaks[key] = max(peaks[key], live)
            if level:
                node = by_name[level]
                tier = (node.spine or node.switch) if role == "spine" else node.switch
                field = f"{FIELD}.{level}." + ("fat_tree.spine" if role == "spine" else "switch")
            else:
                tier, field = endpoint, "hardware.system.network_endpoint"
            if peaks[key] > tier.buffer_bytes:
                raise BufferCapacityError(f"{field}.buffer_bytes: resource {resource} needs {peaks[key]:g} B in a wave, "
                                          f"only {tier.buffer_bytes:g} B installed")
        for resource, peak in peaks.items():
            self.buffer_peaks[resource] = max(self.buffer_peaks[resource], peak)
        for name, seconds in flights.items():
            costs[name].route_seconds = max(costs[name].route_seconds, seconds)
        stages = [] if packets is not None else None
        for level, step in ordered:
            loads = waves[level, step]
            binding = max(loads, key=lambda key: loads[key] / key[0].rate + key[0].latency)
            port, resource = binding
            seconds = loads[binding] / port.rate + port.latency
            costs[port.name].seconds += seconds * repeats
            if stages is not None:
                stages.append({"level": level.name, "stage": step, "seconds_per_round": seconds,
                               "binding": (port.name, port.role, resource),
                               "loads": [{"link": p.name, "role": p.role, "resource": r, "payload_bytes": size,
                                          "line_bits": size * BITS_PER_BYTE / p.payload_ratio if p.wire else None,
                                          "ceiling_payload_bytes_per_s": p.rate} for (p, r), size in loads.items()]})
            for (port, resource), size in loads.items():
                total = size * repeats / ranks
                charge = total * BITS_PER_BYTE * PJ * port.energy
                cost = costs[port.name]
                key = port, resource
                cost.resource_times[key] = cost.resource_times.get(key, 0.0) + size * repeats / port.rate
                cost.resource_bytes[key] += size * repeats
                cost.max_resource_load_seconds = max(cost.max_resource_load_seconds, size / port.rate)
                cost.energy_j += charge
                if port.wire:
                    cost.wire_bytes += total
                    cost.peak_wire_bytes = max(cost.peak_wire_bytes, size)
                    for node in resource:
                        rank = node if type(node) is int else node[0] if len(node) == 1 else None
                        if rank is not None:
                            cost.rank_wire_energy[rank] += charge * ranks / len(resource)
                        else:
                            cost.physical_switch_energy[level.name, node] += charge * ranks / len(resource)
                elif port.switch:
                    cost.switch_energy_j += charge
                    cost.physical_switch_energy[level.name, resource] += charge * ranks
                else:
                    cost.endpoint_work_j += charge
                    cost.rank_work_energy[resource] += charge * ranks
        if storage:
            word_bytes, read, write = storage
            for (link, rank, direction), words in storage_accesses.items():
                cost = costs[link]
                joules = words * word_bytes * BITS_PER_BYTE * PJ * (read if direction == "read" else write)
                cost.endpoint_accesses[rank] += words
                cost.energy_j += joules / ranks
                cost.endpoint_work_j += joules / ranks
                cost.rank_work_energy[rank] += joules
        if packets is not None:
            self.trace.append({"rounds": repeats, "packets_per_round": packets, "stages": stages})

    def empty_costs(self):
        return {port.name: LevelCost(port.name) for port in self.ports.values()}

    def packets(self, messages, ranks, costs):
        """Split a transport exchange into buffer-feasible serialized waves."""
        storage = self.endpoint.total_window_storage if self.endpoint else None
        unit = int(storage[0]) if storage else 1
        pending = [tuple(messages)]
        while pending:
            wave = pending.pop()
            try:
                self.wave(wave, 1, ranks, costs)
            except BufferCapacityError:
                first, second = [], []
                for source, target, amount in wave:
                    split = (int(amount) // unit // 2) * unit
                    first.append((source, target, split))
                    second.append((source, target, amount - split))
                if not any(size for _, _, size in first):
                    if len(wave) <= 1:
                        raise
                    half = len(wave) // 2
                    first, second = wave[:half], wave[half:]
                pending.append(second)
                pending.append(first)


def active_hierarchy(levels, groups):
    ranks = len(groups[0])
    for i, level in enumerate(levels):
        if ranks == level.endpoints and all(max(group) - min(group) + 1 == ranks and min(group) % ranks == 0
                                            for group in groups):
            return levels[:i + 1]
    return ()


def rank_groups(config, ranks, world, parallelism, info, name):
    path = f"workload.collectives.{name}"
    participant_world = config.get("participant_world", world)
    order = config.get("rank_order") or range(participant_world)
    if "participants" in info:
        groups = info["participants"]
        if (not isinstance(groups, (list, tuple)) or not groups or any(
                not isinstance(group, (list, tuple)) or len(group) != ranks or
                any(type(rank) is not int or not 0 <= rank < participant_world for rank in group) for group in groups)):
            raise EvaluationError(f"{path}.participants: give groups of {ranks} distinct logical rank indices")
        flat = [rank for group in groups for rank in group]
        if len(set(flat)) != len(flat):
            raise EvaluationError(f"{path}.participants: groups in one phase cannot reuse logical ranks")
    else:
        axis = info.get("axis")
        if world % ranks:
            raise EvaluationError(f"{path}.group_size: {ranks} ranks do not partition {world} active ranks")
        tp = parallelism.get("tp", DEFAULT_PARALLELISM.tp)
        dp = parallelism.get("dp", DEFAULT_PARALLELISM.dp)
        domain = tp * dp
        if axis == "dp":
            if dp % ranks or world % domain:
                raise EvaluationError(f"{path}.group_size: data-parallel group must partition the declared DP axis")
            stride = tp * (dp // ranks)
            groups = [tuple(start + stripe + i * stride for i in range(ranks))
                      for start in range(0, world, domain) for stripe in range(stride)]
        else:
            groups = [tuple(range(start, start + ranks)) for start in range(0, world, ranks)]
        offset = config.get("rank_offset", int())
        if offset:
            groups = [tuple(rank + offset for rank in group) for group in groups]
    return tuple(tuple(order[rank] for rank in group) for group in groups)


def flat_collective(routes, kind, payload, groups, world, element_bytes, matrix):
    costs = routes.empty_costs()
    ranks = len(groups[0])
    if kind == "p2p":
        routes.packets(((source, target, payload) for source, target in groups), world, costs)
        return costs
    # The flat ring is a logical ring; each edge follows the physical coordinate route.
    offsets = range(1, ranks) if kind == "all_to_all" else (1,)
    for offset in offsets:
        messages = tuple((source, group[(i + offset) % ranks],
                          matrix[i][(i + offset) % ranks] if matrix else payload / ranks)
                         for group in groups for i, source in enumerate(group))
        if kind in ("reduce_scatter", "all_reduce"):
            routes.wave(messages, ranks - 1, world, costs, reduction_bytes=element_bytes)
        if kind in ("all_gather", "all_reduce", "all_to_all"):
            routes.wave(messages, 1 if kind == "all_to_all" else ranks - 1, world, costs)
    return costs


def flat_exchange(routes, kind, payload, groups, world, element_bytes, matrix):
    """Direct all-peer exchange with one block per pair in a barrier wave."""
    costs = routes.empty_costs()
    messages = tuple((src, dst, matrix[i][j] if matrix else payload / len(group))
                     for group in groups for i, src in enumerate(group)
                     for j, dst in enumerate(group) if i != j)
    if kind in ("reduce_scatter", "all_reduce"):
        routes.wave(messages, 1, world, costs, reduction_bytes=element_bytes)
    if kind in ("all_gather", "all_reduce", "all_to_all"):
        routes.wave(messages, 1, world, costs)
    return costs


def hierarchy_axes(levels):
    axes = []
    for level in levels:
        if level.switch:
            axes.append((level.stripes, level.children))
        else:
            axes.extend((level.stripes * prod(level.dims[:axis]), length)
                        for axis, length in enumerate(level.dims) if length > 1)
    return axes


def hierarchical_collective(routes, kind, payload, groups, world, element_bytes, matrix):
    costs = routes.empty_costs()
    axes = hierarchy_axes(routes.levels)
    phases = []
    if kind in ("reduce_scatter", "all_reduce"):
        phases.extend((stride, length, element_bytes) for stride, length in axes)
    if kind in ("all_gather", "all_reduce"):
        phases.extend((stride, length, 0) for stride, length in reversed(axes))
    for stride, length, reduction in phases:
        messages = ((source, source + ((source // stride + 1) % length - source // stride % length) * stride,
                     payload / (stride * length)) for group in groups for source in group)
        routes.wave(messages, length - 1, world, costs, reduction_bytes=reduction)
    return costs


def traffic_matrix(value, ranks, payload, field):
    if (not isinstance(value, (list, tuple)) or len(value) != ranks or any(
            not isinstance(row, (list, tuple)) or len(row) != ranks or
            any(type(size) is not int or size < 0 for size in row) or sum(row) != payload for row in value)):
        raise EvaluationError(f"{field}.traffic_bytes: give a {ranks}×{ranks} matrix of nonnegative integer bytes, "
                              f"with each source row summing to {payload:g} B including self traffic")
    return tuple(map(tuple, value))


def validate_metadata(workload):
    rows = workload.meta.get("collectives", {})
    if not isinstance(rows, dict):
        raise EvaluationError("workload.collectives: expected a mapping by operation name")
    ops = {op.name for op in workload.ops if op.kind == "collective"}
    for name, info in rows.items():
        path = f"workload.collectives.{name}"
        if name not in ops or not isinstance(info, dict):
            raise EvaluationError(f"{path}: name an existing collective operation and give a mapping")
        for key in info.keys() - {"axis", "group_size", "payload_bytes", "participants", "traffic_bytes",
                                  "pattern_note", "group_name"}:
            raise EvaluationError(f"{path}.{key}: unknown collective field")
        for key in ("axis", "pattern_note", "group_name"):
            if key in info and (not isinstance(info[key], str) or not info[key].strip()):
                raise EvaluationError(f"{path}.{key}: give nonempty text")
        axis = info.get("axis")
        if axis is not None and axis not in ("tp", "dp", "ep", "pp") and "participants" not in info:
            raise EvaluationError(f"{path}.axis: give tp, dp, ep, pp or explicit participants")
        if "group_size" in info and (type(info["group_size"]) is not int or info["group_size"] < 1):
            raise EvaluationError(f"{path}.group_size: give a positive integer")
        if "payload_bytes" in info and type(info["payload_bytes"]) not in (int, float):
            raise EvaluationError(f"{path}.payload_bytes: give an integer byte count")


def bind_model_reductions(workload):
    """Bind inferred in-place reductions to the model builder's preceding output."""
    source = workload.meta.get("source")
    if "build_options" not in workload.meta or isinstance(source, dict) and source.get("op_table"):
        return workload
    bound = []
    writes = ()
    for op in workload.ops:
        if op.kind != "collective":
            writes = tuple(a for a in op.accesses if a.write_bytes)
        elif op.collective in ("all_reduce", "reduce_scatter") and not op.accesses:
            matches = [a for a in writes if a.write_bytes == op.collective_bytes]
            if len(matches) == 1:
                tensor = matches[0].tensor
                op = replace(op, compute_fmt=tensor.fmt,
                             accesses=(Access(tensor, read_bytes=op.collective_bytes, write_bytes=op.collective_bytes),))
        elif op.collective in ("all_reduce", "reduce_scatter") and op.accesses:
            formats = {access.tensor.fmt for access in op.accesses}
            if len(formats) == 1:
                op = replace(op, compute_fmt=next(iter(formats)))
        bound.append(op)
    return replace(workload, ops=bound)


class NetworkCollectives:
    name = BACKEND
    model = "routed store-and-forward collective waves on named package network levels"

    def __init__(self, **options):
        self.last_source = ""
        self.last_policy = ""
        self.last_schedule = {}
        self._plans = {}

    def link_costs(self, op, payload, ranks, hw, world, *, stack=None, parallelism=None, info=None):
        if stack:
            raise EvaluationError(f"{FIELD}: package network levels require the routed collective timing model")
        config = hw.system.collective_hierarchy
        info = info or {}
        kind = op.collective
        field = f"workload.collectives.{op.name}"
        if kind == "p2p" and "participants" not in info:
            raise EvaluationError(f"{field}.participants: give explicit [source, destination] rank pairs")
        if kind == "p2p" and ranks != 2:
            raise EvaluationError(f"{field}.group_size: point-to-point transfers need two participants")
        if kind not in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "p2p"):
            raise EvaluationError(f"{field}.kind: unsupported collective {op.collective!r}")
        policy = config["policy"].get(kind, "auto")
        if type(payload) not in (int, float) or payload < 0 or payload % 1:
            raise EvaluationError(f"{field}.payload_bytes: give a nonnegative integer number of bytes")
        if "payload_bytes" in info and info["payload_bytes"] != payload:
            raise EvaluationError(f"{field}.payload_bytes: must equal the operation buffer size")
        endpoint = effective_endpoint(hw, config.get("endpoint"))
        matrix = ()
        if "traffic_bytes" in info:
            if kind != "all_to_all":
                raise EvaluationError(f"{field}.traffic_bytes: only all_to_all uses a traffic matrix")
            matrix = traffic_matrix(info["traffic_bytes"], ranks, payload, field)
        dtype = endpoint.reduction_format if endpoint else op.compute_fmt
        reduction = kind in ("all_reduce", "reduce_scatter")
        if reduction and (dtype != op.compute_fmt or any(a.tensor.fmt != dtype for a in op.accesses)):
            raise EvaluationError(f"{field}: hardware.system.network_endpoint.reduction_format must match "
                                  "the operation and its tensor storage format")
        typed = reduction or kind == "all_gather"
        if kind == "all_gather":
            formats = {access.tensor.fmt for access in op.accesses}
            if len(formats) > 1:
                raise EvaluationError(f"{field}: all_gather needs one tensor storage format")
            dtype = next(iter(formats), op.compute_fmt)
        element = format_bytes(1, dtype) if typed else 1
        if element % 1 or payload % element:
            raise EvaluationError(f"{field}.payload_bytes: give a whole number of {dtype} elements")
        padded = payload
        if kind == "all_reduce":
            padded = ceil(payload / (ranks * element)) * ranks * element
        elif kind != "p2p" and not matrix and payload % (ranks * element):
            raise EvaluationError(f"{field}.payload_bytes: use equal, integral shards across {ranks} ranks")
        if config.get("representative_rank_only"):
            world = max(ranks, world)
        groups = rank_groups(config, ranks, world, parallelism or {}, info, op.name)
        if payload == 0 or ranks == 1:
            self.last_source, self.last_schedule = "", {}
            return ()
        key = kind, payload, groups, world, element, matrix
        if key in self._plans:
            self.last_policy, self.last_source, self.last_schedule, costs = self._plans[key]
            return costs
        levels = config["levels"]
        active = active_hierarchy(levels, groups)
        candidates = {}
        traces = {}
        ineligible = {}
        for name, model, topology in (("hierarchical", hierarchical_collective, active),
                                       ("flat", flat_collective, levels), ("flat_exchange", flat_exchange, levels)):
            if policy not in (name, "auto"):
                continue
            if name == "hierarchical" and (not active or kind in ("all_to_all", "p2p")):
                ineligible[name] = "requires a reduction or gather in an aligned full group at a network level"
                continue
            if name == "flat_exchange" and (kind == "p2p" or kind == "all_to_all" and policy != name):
                continue
            try:
                routes = Routes(topology, hw.links, endpoint, trace=config.get("trace", False))
                candidates[name] = model(routes, kind, padded, groups, world, element, matrix)
                traces[name] = routes.trace
            except BufferCapacityError as error:
                ineligible[name] = str(error)
        if not candidates:
            raise CollectiveFeasibilityError(field, ineligible)
        seconds = {name: sum(cost.seconds for cost in costs.values()) for name, costs in candidates.items()}
        selected = min(seconds, key=seconds.get)
        self.last_policy = selected
        self.last_source = f"{selected} package-network schedule ({policy} policy)"
        self.last_schedule = {"kind": kind, "requested_policy": policy, "selected_policy": selected,
                              "nominal_candidate_seconds": seconds, "ineligible": ineligible,
                              "logical_bytes_per_participant": payload, "transport_buffer_bytes_per_participant": padded,
                              "participants_per_group": ranks, "concurrent_groups": len(groups),
                              "energy_denominator_ranks": world,
                              "traffic": ("declared matrix" if matrix else "uniform pairwise") if kind == "all_to_all" else "collective",
                              "reduction_format": dtype if kind in ("all_reduce", "reduce_scatter") else None}
        if typed:
            self.last_schedule["logical_element_format"] = dtype
        if endpoint is not None:
            self.last_schedule["endpoint"] = {"workspace_tier": endpoint.buffer_tier,
                                               "installed_buffer_bytes": endpoint.buffer_bytes,
                                               "effective_io_payload_gbps": endpoint.io_gbps,
                                               **({"io_pj_per_bit_including_storage": endpoint.io_pj_per_bit}
                                                  if endpoint.total_window_storage is None else {
                                                      "io_circuit_pj_per_bit": endpoint.io_pj_per_bit,
                                                      "storage_read_pj_per_bit": endpoint.total_window_storage[1],
                                                      "storage_write_pj_per_bit": endpoint.total_window_storage[2]})}
        costs = tuple(cost for cost in candidates[selected].values() if cost.seconds or cost.wire_bytes or cost.energy_j)
        self.last_schedule["links"] = {cost.name: {
            "peak_directional_wire_bytes_per_wave": cost.peak_wire_bytes,
            "max_serialization_seconds_per_wave": cost.max_resource_load_seconds,
            "max_level_route_seconds_per_wave": cost.route_seconds,
            "busiest_resource_seconds_per_collective": max(cost.resource_times.values(), default=float()),
            "binding_resource": resource,
            "system_payload_hop_bytes": cost.wire_bytes * world,
            "encoded_line_bits": sum(bytes_ * BITS_PER_BYTE / port.payload_ratio
                                     for (port, _), bytes_ in cost.resource_bytes.items() if port.wire),
        } for cost in costs for resource in [binding_resource(cost)]}
        if traces[selected] is not None:
            self.last_schedule["trace"] = traces[selected]
            self.last_schedule["physical_groups_in_logical_order"] = groups
            order = config.get("rank_order") or range(config.get("participant_world", world))
            inverse = {rank: index for index, rank in enumerate(order)}
            self.last_schedule["logical_groups"] = [tuple(inverse[rank] for rank in group) for group in groups]
            if kind in ("all_reduce", "reduce_scatter", "all_gather"):
                from noblewoods.collective_shards import shard_flow

                self.last_schedule["shards"] = shard_flow(
                    groups, hierarchy_axes(active) if selected == "hierarchical" else (), kind, payload, padded,
                    direct=selected == "flat_exchange")
        for cost in costs:
            cost.resource_times.clear()
            cost.resource_bytes.clear()
        self._plans[key] = self.last_policy, self.last_source, self.last_schedule, costs
        return costs


def binding_resource(cost):
    if not cost.resource_times:
        return None
    port, resource = max(cost.resource_times, key=cost.resource_times.get)
    return {"link": port.name, "role": port.role, "physical_resource": resource,
            "payload_ceiling_bytes_per_s": port.rate}


def network_idle(levels, links):
    """Installed link and switch standby per installed rank, split at the package boundary."""
    die, missing, total = {}, [], 0.0
    for level in levels:
        link = links[level.link]
        if link.leakage_w_per_lane is None:
            missing.append(link.name)
        else:
            # One unidirectional model includes both endpoints; full duplex has two such paths.
            # A direct link is shared by two ranks; an access link has only one rank endpoint.
            watts = link.leakage_w_per_lane * link.lanes * level.ports
            die[f"static:collective:{level.name}"] = watts
            total += watts * (2 if level.switch else 1)
        if level.switch:
            idle = level.switch.idle_w * level.leaves
            if level.uplink:
                idle += (level.spine or level.switch).idle_w * level.uplinks
            total += idle / level.endpoints
        if level.uplink:
            uplink = links[level.uplink]
            if uplink.leakage_w_per_lane is None:
                missing.append(uplink.name)
            else:
                total += (2 * uplink.leakage_w_per_lane * uplink.lanes * level.leaves * level.uplinks
                          / level.endpoints)
    return die, total, missing


def network_host_standby(hw, idle_by_component):
    """Installed standby per emitting logic die, in watts per active rank."""
    inventory = hw.meta.get("package_network", hw.meta.get("fabric", {}))
    hosts = {}
    for name, row in inventory.get("network_levels", {}).items():
        watts = idle_by_component.get(f"static:collective:{name}", 0.0)
        if watts:
            host = row["host"]
            hosts[host] = hosts.get(host, 0.0) + watts
    return hosts


def switch_power_rows(levels, links, energies, seconds, *, use_static):
    """Physical switch core and its own half of the adjacent duplex PHY pairs."""
    rows = []
    for level in levels:
        if level.switch is None:
            continue
        access = links[level.link]
        uplink = links[level.uplink] if level.uplink else None

        def lane_idle(link):
            return link.lanes * (link.leakage_w_per_lane or float())

        for role, tier, count, idle in (
            ("leaf", level.switch, level.leaves,
             lane_idle(access) * (level.stripes * level.leaf_children if uplink else level.endpoints)
             + (lane_idle(uplink) * level.uplinks if uplink else float())),
            ("spine", level.spine or level.switch, level.uplinks, lane_idle(uplink) * level.leaves if uplink else float()),
        ):
            if not count:
                continue
            peak = max(((value, node) for (name, node), value in energies.items()
                        if name == level.name and node[1] == role), default=(float(), None))
            rows.append({"level": level.name, "tier": role, "hottest_resource": peak[1],
                         "power_w": peak[0] / seconds + (tier.idle_w + idle if use_static else float()),
                         "power_limit_w": tier.power_limit_w})
    return rows


def register():
    _register_native_collective(BACKEND, NetworkCollectives)
