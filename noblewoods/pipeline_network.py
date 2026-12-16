"""Physical routes for tensor, data, expert and pipeline groups."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace

from noblewoods.backends.builtin import default_dims, ring_sent_bytes
from noblewoods.clock_domains import bridge_component, link_handoff_charges, link_handoffs
from noblewoods.evaluate import BITS_PER_BYTE, NS, PJ, local_level, resolved_interconnect
from noblewoods.expert_network_inputs import exchange_inputs
from noblewoods.fabric_collectives import LinkCost
from noblewoods.floorplan_network import phase_times, port_pairs, shared_wire_id
from noblewoods.marginal_trace import maximum
from noblewoods.mappers.base import EvaluationError, LevelTraffic, UNVALIDATED, link_path, transfer_times
from noblewoods.spec import Interconnect

_FLAT_RANKS_PER_PACKAGE = 1
_FULL_PORT_SHARE = 1.0


@dataclass(frozen=True)
class RouteCharge:
    seconds: float
    transfers: tuple
    relays: tuple
    traversals: dict
    clock_seconds: dict = field(default_factory=dict)
    clock_energy: dict = field(default_factory=dict)
    rank_clock_energy: dict = field(default_factory=dict)
    rank_off_die_clock_energy: dict = field(default_factory=dict)


class PipelineNetwork:
    """Route on installed ports using contiguous rank groups and shortest paths."""

    def __init__(self, hw, parallelism, ranks=None, relay_ranks=None):
        self.par = parallelism
        self.width = parallelism.tp * parallelism.dp
        self.local = hw.system.collective_hierarchy.get("ranks_per_package", _FLAT_RANKS_PER_PACKAGE)
        self.hierarchy = bool(hw.system.collective_hierarchy)
        self.edges = {}
        self.peers = defaultdict(list)
        self.labels = {}
        self.routes = {}
        self.charges = {}
        self.physical_links = {}
        self.switches = {}
        self.idle_ports = {}
        self.hw = hw
        self.die_clock_components = {bridge_component(pair) for pair, bridge in hw.meta.get("_clock_bridges", {}).items()
                                     if bridge.on_logic_die}
        self.local_memory = local_level(hw)
        primary = resolved_interconnect(hw)
        count = hw.system.chips
        networks = hw.meta.get("fabric", {}).get("networks", {})
        if self.local > 1:
            inside = Interconnect(**hw.system.collective_hierarchy["within"])
            for start in range(0, count, self.local):
                self._install("within", self.local, inside, networks.get("within", {}),
                              tuple(range(start, start + self.local)), start)
            for offset in range(self.local):
                self._install("between", count // self.local, primary, networks.get("between", {}),
                              tuple(range(offset, count, self.local)), offset)
        else:
            level = "within" if "within" in networks else "between"
            self._install(level, count, primary, networks.get(level, {}), tuple(range(count)), 0)
        self.mesh = not hw.system.collective_hierarchy and primary.topology in {"mesh2d", "torus2d"}
        suggested = self._rank_groups(primary, count)
        self.ranks = ranks if ranks is not None else suggested
        self.active = {rank for group in self.ranks for rank in group}
        self.relay_candidates = set(range(count) if relay_ranks is None else relay_ranks) - self.active
        self.relay_ranks = set()
        self.stage_of = {rank: stage for stage, group in enumerate(self.ranks) for rank in group}

    def _rank_groups(self, link, count):
        p = self.par
        if self.mesh:
            width, height = link.dims or default_dims(count, link.topology)
            self.labels.update({n: f"mesh_rank_{n % width}_{n // width}" for n in range(count)})
            rows = p.pp * p.dp
            if p.tp <= width and rows <= height:
                return tuple(tuple(column + row * width for row in range(stage * p.dp, (stage + 1) * p.dp)
                                   for column in range(p.tp)) for stage in range(p.pp))
            if p.tp <= height and rows <= width:
                return tuple(tuple(row + column * width for row in range(stage * p.dp, (stage + 1) * p.dp)
                                   for column in range(p.tp)) for stage in range(p.pp))
        return tuple(tuple(range(stage * self.width, (stage + 1) * self.width)) for stage in range(p.pp))

    def label(self, rank):
        return self.labels.get(rank, f"rank_{rank}")

    def _install(self, level, count, link, network, ranks, instance):
        if count <= 1:
            return
        if any(value is None for value in (link.topology, link.links_per_chip, link.link_bandwidth_bytes_per_s,
                                           link.latency_us)):
            raise EvaluationError(f"hardware.system.{level}: pipeline routing needs topology, bandwidth and latency")
        placed = network.get("directed_edges", ())
        if link.dims and tuple(link.dims) != default_dims(count, link.topology) and not placed:
            raise EvaluationError(f"hardware.system.{level}.dims: nondefault dimensions need an explicit port graph")
        split, forwarding = exchange_inputs(link.topology, link.endpoint_energy_split, link.switch_forwarding,
                                            f"hardware.system.{level}")
        typed = self.hw.links.get(link.link)
        self.physical_links[level] = link.link
        if typed is not None:
            self.idle_ports[link.link] = network.get("links_per_chip", link.links_per_chip)
        shared = typed is not None and typed.shared_directions
        supply = network.get("delivery_bandwidth", {})
        scalar = {"effective_bytes_per_s": link.link_bandwidth_bytes_per_s,
                  "installed_bytes_per_s": supply.get("installed_external_bytes_per_s", link.link_bandwidth_bytes_per_s),
                  "endpoint_bytes_per_s": supply.get("endpoint_bytes_per_s", link.endpoint_bytes_per_s),
                  "ethernet": link.ethernet,
                  "binding": supply.get("binding", "declared link"),
                  "latency_ns": link.latency_us * 1000, "energy_pj_per_bit": link.energy_pj_per_bit,
                  "endpoint_energy_pj_per_bit": float(), "from_branches": (), "to_branches": ()}
        missing_energy = (None if link.energy_pj_per_bit is not None else
                          f"links.{link.link}.energy_pj_per_bit" if link.link else "system.interconnect.energy_pj_per_bit")
        if link.topology == "switch":
            # Every rank uses one declared port. Each switch crossing visits both legs.
            switch = f"switch_{level}_{instance}"
            if forwarding is None:
                raise EvaluationError(f"hardware.system.{level}.switch_forwarding: pipeline routes require stated "
                                      "switch service, energy and buffer capacity")
            self.switches[switch] = forwarding
            branches = network.get("port_branches", {})
            port = min(branches) if branches else 0
            endpoint = network.get("endpoint_energy_pj_per_bit", float())
            for rank in ranks:
                self._add(level, rank, switch, {**scalar, "missing_energy": missing_energy, "from_port": port, "to_port": rank,
                                               "from_branches": branches.get(port, ()),
                                               "endpoint_energy_pj_per_bit": endpoint}, shared, split)
                self._add(level, switch, rank, {**scalar, "missing_energy": missing_energy, "from_port": rank, "to_port": port,
                                               "to_branches": branches.get(port, ()),
                                               "endpoint_energy_pj_per_bit": endpoint}, shared, split)
            return
        if not placed:
            placed = [{**scalar, "from_rank": a, "to_rank": b, "from_port": ap, "to_port": bp}
                      for a0, ap0, b0, bp0, _ in port_pairs(link.topology, count)
                      for a, ap, b, bp in ((a0, ap0, b0, bp0), (b0, bp0, a0, ap0))]
        for row in placed:
            row = {**row, "installed_bytes_per_s": scalar["installed_bytes_per_s"], "missing_energy": missing_energy}
            self._add(level, ranks[row["from_rank"]], ranks[row["to_rank"]], row, shared, split)

    def _add(self, level, source, target, row, shared, split):
        edge = (source, target)
        if edge in self.edges:
            return  # Parallel installed lanes outside the selected route stay idle.
        self.edges[edge] = {**row,
                            "installed_bytes_per_s": row.get("installed_bytes_per_s", row["effective_bytes_per_s"]),
                            "endpoint_bytes_per_s": row.get("endpoint_bytes_per_s"),
                            "binding": row.get("binding", "declared link"),
                            "from_rank": source, "to_rank": target, "level": level, "endpoint_split": split}
        if self.hierarchy:
            for side in ("from", "to"):
                port = f"{side}_port"
                self.edges[edge][f"{side}_slot"] = row[port]
                self.edges[edge][port] = f"{level}/{row[port]}"
        if shared and "external_latency_ns" in row:
            self.edges[edge]["shared_wire"] = shared_wire_id(
                level, source, row["from_port"], target, row["to_port"])
        elif shared:
            for side in ("from", "to"):
                self.edges[edge][f"{side}_branches"] = (*row[f"{side}_branches"], {
                    "to": "shared external conductor", "source_share": _FULL_PORT_SHARE, "shared_directions": True,
                    "bandwidth_bytes_per_s": row["effective_bytes_per_s"], "latency_ns": float(),
                })
        self.peers[source].append(target)

    def route(self, source, target):
        key = (source, target)
        if key in self.routes:
            return self.routes[key]
        for powered in (self.active | self.relay_ranks, self.active | self.relay_candidates):
            visited = {source: None}
            queue = deque((source,))
            while queue and target not in visited:
                here = queue.popleft()
                for peer in self.peers[here]:
                    if peer not in visited and (peer in powered or isinstance(peer, str)):
                        visited[peer] = here
                        queue.append(peer)
            if target in visited:
                break
        else:
            raise EvaluationError(f"workload.pipeline.relay_ranks: no installed route from {self.label(source)} "
                                  f"to {self.label(target)} within the powered rank selection")
        path = []
        while target != source:
            previous = visited[target]
            path.append((previous, target))
            if previous in self.relay_candidates:
                self.relay_ranks.add(previous)
            target = previous
        result = tuple(reversed(path))
        self.routes[key] = result
        return result

    def _groups(self, stage, axis, size, expert):
        ranks = self.ranks[stage]
        tp, dp, ep = self.par.tp, self.par.dp, self.par.ep
        if axis == "dp":
            span = max(1, ep // tp) if expert else 1
            return [ranks[start * tp + stripe::span * tp] for start in range(span) for stripe in range(tp)]
        if axis == "tp" and expert and size < tp:
            stride = ep
            return [ranks[start + stripe:start + tp:stride]
                    for start in range(0, dp * tp, tp) for stripe in range(stride)]
        return [ranks[start:start + size] for start in range(0, len(ranks), size)]

    def _relay(self, rank, amount):
        if rank in self.switches:
            switch = self.switches[rank]
            if amount > switch.buffer_bytes:
                raise EvaluationError(f"hardware.system.switch_forwarding.buffer_bytes: {rank} needs {amount:g} B "
                                      f"for a wave and installs {switch.buffer_bytes:g} B")
            return (amount / switch.bandwidth_bytes_per_s + switch.latency_ns * NS,
                    amount * switch.energy_pj_per_bit * BITS_PER_BYTE * PJ)
        level = self.local_memory
        if level.technology != "sram" or link_path(level) or level.location != "on_die":
            raise EvaluationError("workload.pipeline.stages[].ranks: forwarding needs compute-local SRAM")
        seconds = self.relay_memory_service(amount)
        seconds += ((level.latency_ns or 0.0) + (level.write_latency_ns or 0.0)) * NS
        write = level.energy_pj_per_bit if level.write_energy_pj_per_bit is None else level.write_energy_pj_per_bit
        joules = (None if level.energy_pj_per_bit is None else
                  amount * (level.energy_pj_per_bit + write) * BITS_PER_BYTE * PJ)
        return seconds, joules

    def relay_memory_service(self, amount):
        level = self.local_memory
        accesses = {level.name: {"relay": LevelTraffic(read_bytes=amount, write_bytes=amount)}}
        return transfer_times(self.hw, accesses, _FULL_PORT_SHARE)[f"memory:{level.name}"]

    def charge(self, stage, op, payload, size, info):
        key = (stage, op.name)
        if key not in self.charges:
            self.charges[key] = self._charge(stage, op, payload, size, info)
        return self.charges[key]

    def rank_energy_bound(self, route):
        energy = Counter()
        for edge, amount, _ in route.transfers:
            link = self.edges[edge]
            coefficient = link["energy_pj_per_bit"]
            if coefficient is None:
                continue
            joules = amount * BITS_PER_BYTE * PJ * coefficient
            split = link["endpoint_split"]
            shares = (split.tx_fraction, 1 - split.tx_fraction) if split else (1.0, 1.0)
            for rank, share in zip(edge, shares):
                if rank in self.active or rank in self.relay_ranks:
                    energy[rank] += joules * share
        for rank, _, _, joules, _ in route.relays:
            if joules is not None and (rank in self.active or rank in self.relay_ranks):
                energy[rank] += joules
        energy.update(route.rank_clock_energy)
        return energy

    def _charge(self, stage, op, payload, size, info):
        payloads = []
        if op.collective == "p2p":
            peer = stage - 1 if op.phase == "train_bwd" else stage + 1
            payloads.append((tuple(zip(self.ranks[stage], self.ranks[peer])), payload, 1))
        else:
            axis = info["axis"]
            expert = op.name == "grad_sync.expert" or info.get("pattern_note") is not None and size < self.par.tp
            groups = self._groups(stage, axis, size, expert)
            if any(len(group) != size for group in groups):
                raise EvaluationError(f"workload.parallelism.{axis}: cannot place {op.name} across groups of {size}")
            if op.collective == "all_to_all":
                for shift in range(1, size):
                    pairs = tuple((rank, group[(i + shift) % size])
                                  for group in groups for i, rank in enumerate(group))
                    payloads.append((pairs, payload / size, 1))
            else:
                chunk = payload / size
                pairs = tuple((rank, group[(i + 1) % size]) for group in groups for i, rank in enumerate(group))
                payloads.append((pairs, chunk, round(ring_sent_bytes(op.collective, payload, size) / chunk)))
        return self._price_packets(payloads)

    def point_to_point(self, source, target, payload):
        return self._price_packets(((((source, target),), payload, 1),))

    def _price_packets(self, payloads):
        seconds = 0.0
        transfers = []
        relays = []
        traversals = Counter()
        clock_seconds, clock_energy, rank_clock_energy = Counter(), Counter(), Counter()
        rank_off_die_clock_energy = Counter()
        clocked = bool(self.hw.meta.get("_clock_bridges"))
        for pairs, chunk, rounds in payloads:
            phases = defaultdict(Counter)
            forwarded = defaultdict(Counter)
            clock_routes = defaultdict(list)
            for source, target in pairs:
                path = self.route(source, target)
                for hop, edge in enumerate(path):
                    phases[hop][edge] += chunk
                    if clocked:
                        physical = self.physical_links[self.edges[edge]["level"]]
                        if physical:
                            sender, receiver = edge
                            launch = {} if sender in self.switches else link_handoffs(
                                self.hw, physical, outgoing=chunk, include_bank=hop == 0, directed=True)
                            capture = {} if receiver in self.switches else link_handoffs(
                                self.hw, physical, incoming=chunk, include_bank=hop + 1 == len(path), directed=True)
                            clock_routes[hop].append((sender, launch, receiver, capture, chunk))
                    if hop + 1 < len(path):
                        forwarded[hop][edge[1]] += chunk
            for hop, phase in sorted(phases.items()):
                for level in {self.edges[edge]["level"] for edge in phase}:
                    traversals[level] += rounds
                priced = [(self.edges[edge], amount) for edge, amount in phase.items()]
                directed = [] if clocked else None
                times = phase_times(priced, directed=directed)
                phase_seconds = maximum(times)
                seconds += rounds * phase_seconds
                transfers.extend((edge, amount * rounds, time * rounds)
                                 for edge, amount, time in zip(phase, phase.values(), times))
                buffered = []
                for rank, amount in forwarded[hop].items():
                    delay, joules = self._relay(rank, amount)
                    relays.append((rank, amount, rounds, None if joules is None else joules * rounds, delay * rounds))
                    buffered.append(delay)
                seconds += rounds * maximum(buffered, default=float())
                if clocked:
                    window = dict(zip(phase, directed, strict=True))
                    delays, by_rank, _ = link_handoff_charges(self.hw, clock_routes[hop], window, phase_seconds=phase_seconds)
                    for rank, components in by_rank.items():
                        for component, joules in components.items():
                            clock_energy[component] += joules * rounds
                            if rank in self.stage_of or rank in self.relay_ranks:
                                rank_clock_energy[rank] += joules * rounds
                                if component not in self.die_clock_components:
                                    rank_off_die_clock_energy[rank] += joules * rounds
                    clock_seconds.update({component: delay * rounds for component, delay in delays.items()})
        return RouteCharge(seconds, tuple(transfers), tuple(relays), dict(traversals),
                           dict(clock_seconds), dict(clock_energy), dict(rank_clock_energy),
                           dict(rank_off_die_clock_energy))


class ScheduledCollective:
    """Adapter from the evaluator's per-rank cost contract to a complete rank map."""

    name = "scheduled_pipeline"
    model = "store-and-forward routes on installed links and ports"
    validation = UNVALIDATED
    physical_rank_map = True

    def __init__(self, *, network, stage, collectives):
        self.network = network
        self.stage = stage
        self.collectives = collectives
        self.physical_network_links = network.idle_ports

    def link_costs(self, op, payload, ranks, interconnect, system=None, stack=None):
        charge = self.network.charge(self.stage, op, payload, ranks, self.collectives[op.name])
        totals = defaultdict(lambda: [0.0, 0.0, 0.0])
        missing = {}
        for edge, amount, _ in charge.transfers:
            row = self.network.edges[edge]
            total = totals[row["level"]]
            total[0] += amount
            if row["missing_energy"]:
                missing[row["level"]] = row["missing_energy"]
            else:
                total[1] += amount * row["energy_pj_per_bit"]
            total[2] += amount * row["endpoint_energy_pj_per_bit"]
        for rank, _, _, joules, _ in charge.relays:
            label = "rank_forwarding" if rank not in self.network.switches else "switch_forwarding"
            row = totals[label]
            if joules is None:
                missing[label] = f"memory.{self.network.local_memory.name}.energy_pj_per_bit"
            else:
                row[1] += joules / (BITS_PER_BYTE * PJ)
                if rank not in self.network.switches:
                    row[2] += joules / (BITS_PER_BYTE * PJ)
        scale = BITS_PER_BYTE * PJ / self.network.width
        costs = [LinkCost(level, 0.0, wire / self.network.width, None if level in missing else energy * scale,
                          missing_energy=missing.get(level), endpoint_energy_j=endpoint * scale,
                          traversals=charge.traversals.get(level, int()),
                          physical_link=self.network.physical_links.get(level))
                 for level, (wire, energy, endpoint) in totals.items()]
        if costs:
            costs[0] = replace(costs[0], seconds=charge.seconds)
        costs.extend(LinkCost(component, seconds, float(), charge.clock_energy[component] / self.network.width)
                     for component, seconds in charge.clock_seconds.items())
        return costs

    def collective_time(self, op, sent_bytes, npus, interconnect, system=None, stack=None):
        return sum(x.seconds for x in self.link_costs(op, sent_bytes, npus, interconnect, system, stack))
