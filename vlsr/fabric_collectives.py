"""Two-level collectives for contiguous groups of independent package ranks."""
from collections import Counter
from dataclasses import dataclass, replace
from math import prod

from vlsr.backends import _register_native_collective
from vlsr.backends.builtin import AlphaBeta, alpha_beta, default_dims
from vlsr.ethernet import endpoint_rate_basis, peer_bundle_ports
from vlsr.floorplan_network import phase_times, port_loads, wire_loads
from vlsr.mappers.base import EvaluationError

# Use the evaluator unit conventions for link-energy accounting.
from vlsr.evaluate import BITS_PER_BYTE, NS, PJ, US
from vlsr.marginal_trace import total
from vlsr.spec import Interconnect

POINT_TO_POINT_ROUNDS = 1


@dataclass(frozen=True)
class LinkCost:
    name: str
    seconds: float
    wire_bytes: float
    energy_j: float | None
    missing_energy: str | None = None
    endpoint_energy_j: float | None = None
    traversals: int = int()
    clock_messages: tuple[tuple[float, int], ...] = ()
    physical_link: str | None = None
    # Payload, dependent rounds, concurrent messages, and directed carrier timing per round.
    clock_carriers: tuple[tuple[float, int, int, tuple[float, tuple[tuple[float, float, float], ...]]], ...] = ()


def startup_traversals(operation, payload, group, link, elapsed, *, ports_per_peer=1):
    if not link.latency_us:
        return 0
    without_startup = alpha_beta(operation, payload, group, replace(link, latency_us=float()),
                                 ports_per_peer=ports_per_peer)["time_s"]
    return round((elapsed - without_startup) / (link.latency_us * 1e-6))


def clock_rounds(kind, payload, ranks, link):
    """Per-rank message sizes and repeat counts in dependency order."""
    if not payload or ranks <= 1:
        return ()
    if kind == "p2p":
        return ((payload, POINT_TO_POINT_ROUNDS),)
    if kind == "all_to_all":
        return ((payload / ranks, ranks - 1),)
    dimensions = tuple(link.dims or default_dims(ranks, link.topology))
    if prod(dimensions) != ranks:
        dimensions = default_dims(ranks, link.topology)
    if link.topology == "fully_connected":
        # A rank sends one independently rounded shard to each peer.
        return ((payload / ranks, (ranks - 1) * (2 if kind == "all_reduce" else 1)),)
    rounds = []
    if kind in {"reduce_scatter", "all_reduce"}:
        size = payload
        for length in dimensions:
            size /= length
            if length > 1:
                rounds.append((size, length - 1))
    if kind in {"all_gather", "all_reduce"}:
        size = payload / ranks
        for length in reversed(dimensions):
            if length > 1:
                rounds.append((size, length - 1))
                size *= length
    return tuple(rounds)


def _placed_serialization(transfers):
    from vlsr.ethernet import serialization_seconds

    ports = port_loads(transfers)
    shared = wire_loads([(edge, amount) for edge, amount in transfers if "shared_wire" in edge])
    return max(max(serialization_seconds(amount, edge["effective_bytes_per_s"], edge.get("ethernet"),
                                         drain=True, endpoint_rate=edge.get("endpoint_bytes_per_s"))
                   for edge, amount in transfers),
               max((row["bytes"] / row["rate"] for row in shared.values()), default=0.0),
               max((row["bytes"] / row["rate"] for row in ports.values()), default=0.0))


def placed_collective(label, kind, group, payload, link, network, *, realistic=False):
    """Price the rank pairs selected by the existing collective algorithm."""
    topology = link.topology
    equivalent = network["equivalent_edges"]
    edges = network["directed_edges"]
    ports_per_peer = network.get("ports_per_peer", 1)
    bundled = ports_per_peer > 1 and equivalent and group > 1
    unassigned = (kind == "p2p" or group != network["installed_group"] or topology == "switch"
                  or kind == "all_to_all" and topology != "fully_connected")
    if equivalent and unassigned and not bundled:
        cost = alpha_beta(kind, payload, group, link)
        rounds = clock_rounds(kind, payload, group, link)
        directed_seconds = alpha_beta(kind, payload, group, replace(link, latency_us=0.0))["time_s"]
        directed_elapsed = cost["time_s"]
        shared_elapsed = directed_elapsed
        bit_j = cost["wire"] * BITS_PER_BYTE * PJ
        traversals = startup_traversals(kind, payload, group, link, cost["time_s"])
        if topology == "switch" and kind != "p2p":
            share = cost["wire"] / len(network["port_branches"])
            # The switch's wire bytes already count send and receive legs.
            service = [share * branch["source_share"] / branch["bandwidth_bytes_per_s"]
                       / (1 if branch["shared_directions"] else len(("send", "receive")))
                       for branches in network["port_branches"].values() for branch in branches]
            port_service = max(service, default=float())
            cost["time_s"] = max(cost["time_s"], port_service)
            shared_elapsed = cost["time_s"]
        elif kind != "p2p" and (any("shared_wire" in edge for edge in edges) or
                               any(branch["shared_directions"]
                                   for branches in network["port_branches"].values() for branch in branches)):
            raise EvaluationError(f"hardware.floorplan: system.{label} {kind} needs physical chip/port assignments "
                                  "for shared conductors; install separate directions or use an explicit routed policy")
        total_message_bytes = sum(size * count for size, count in rounds)
        carriers = []
        for size, count in rounds:
            fraction = size / total_message_bytes
            elapsed = directed_elapsed * fraction
            window = (cost["time_s"] * fraction,
                      ((elapsed, directed_seconds * fraction, shared_elapsed * fraction),))
            carriers.append((size, count, 1, window))
        return LinkCost(label, cost["time_s"], cost["wire"],
                        None if link.energy_pj_per_bit is None else bit_j * link.energy_pj_per_bit,
                        missing_energy=f"links.{link.link}.energy_pj_per_bit" if link.energy_pj_per_bit is None else None,
                        endpoint_energy_j=bit_j * network["endpoint_energy_pj_per_bit"],
                        clock_messages=rounds, physical_link=link.link, traversals=traversals, clock_carriers=tuple(carriers))
    if unassigned and not bundled:
        raise EvaluationError(f"hardware.floorplan: system.{label} {kind} cannot assign heterogeneous ports "
                              f"to a {group}-rank collective; use equivalent edges or an explicit routed policy")

    phases = []
    flight = 0.0
    traversals = int()
    priced_ranks = group
    if kind == "p2p":
        paths = [edge for edge in edges if edge["from_rank"] == 0 and edge["to_rank"] == 1]
        phases.append((paths, payload / ports_per_peer, 1))
        priced_ranks = 1
    elif topology == "fully_connected":
        paths = (edges if group == network["installed_group"] else
                 [edge for edge in edges if max(edge["from_rank"], edge["to_rank"]) < group])
        phases.append((paths, payload / group / ports_per_peer, 2 if kind == "all_reduce" else 1))
    else:
        from vlsr.backends.astrasim import modelled_links_per_chip

        dims = default_dims(group, topology)
        modeled = modelled_links_per_chip(topology, group)
        if realistic and modeled and link.links_per_chip == modeled:
            # The concurrent-axis model assigns equal bytes to each direction
            # and sums its per-axis flight distances.
            passes = 2 if kind == "all_reduce" else 1
            chunk = (group - 1) / group * payload / modeled
            for axis, length in enumerate(dims):
                if length > 1:
                    slowest = max(row["latency_ns"] for row in edges if row["axis"] == axis)
                    hops = passes * (length // 2)
                    flight += hops * slowest * NS
                    traversals += hops
            phases.append((edges, chunk, passes))
        else:
            active = [[edge for edge in edges if edge["axis"] == axis and (edge["forward"] or length == 2)]
                      for axis, length in enumerate(dims)]
            size = payload
            if kind in ("reduce_scatter", "all_reduce"):
                for length, ring in zip(dims, active):
                    size /= length
                    if ring:
                        phases.append((ring, size, length - 1))
            if kind in ("all_gather", "all_reduce"):
                size = payload / group
                for length, ring in reversed(list(zip(dims, active))):
                    if ring:
                        phases.append((ring, size, length - 1))
                    size *= length
    seconds, wire, energy, endpoint = flight, 0.0, 0.0, 0.0
    carriers = []
    for paths, chunk, rounds in phases:
        transfers = [(row, chunk) for row in paths]
        stripes = max(Counter(row["from_rank"] for row in paths).values())
        directed = []
        phase = max(phase_times(transfers, directed=directed))
        carriers.append((chunk, rounds, stripes, (phase, tuple(directed))))
        if flight:
            # The concurrent-axis model has a separate sum of wire flights.
            serial = chunk / min(row["effective_bytes_per_s"] for row in paths)
            shared = wire_loads([(row, amount) for row, amount in transfers if "shared_wire" in row])
            wire_hold = max((load["bytes"] / load["rate"] for load in shared.values()), default=serial)
            seconds = max(seconds + rounds * max(serial, wire_hold),
                          rounds * max(phase_times(transfers, include_hop_flight=False)))
        else:
            seconds += rounds * phase
            traversals += rounds
        per_edge = rounds * chunk / priced_ranks
        wire += len(paths) * per_edge
        if link.energy_pj_per_bit is not None:
            energy += sum(row["energy_pj_per_bit"] for row in paths) * per_edge * BITS_PER_BYTE * PJ
        endpoint += sum(row["endpoint_energy_pj_per_bit"] for row in paths) * per_edge * BITS_PER_BYTE * PJ
    return LinkCost(label, seconds, wire, None if link.energy_pj_per_bit is None else energy,
                    missing_energy=f"links.{link.link}.energy_pj_per_bit" if link.energy_pj_per_bit is None else None,
                    endpoint_energy_j=endpoint, clock_messages=clock_rounds(kind, payload, group, link),
                    physical_link=link.link, traversals=traversals, clock_carriers=tuple(carriers))


class Hierarchy(AlphaBeta):
    name = "fabric_hierarchy"
    model = "two-level intra-package/inter-package collectives with concurrent outer rank stripes"

    def link_costs(self, op, payload, ranks, interconnect, system=None, stack=None):
        if stack:
            raise EvaluationError("the hierarchical fabric does not use single-tier calibrated collective stacks")
        config = system.collective_hierarchy
        local = config["ranks_per_package"]
        inside = Interconnect(**config["within"])
        kind = op.collective
        steps = []
        placed = config.get("placed_networks", {})

        def add(label, operation, group, size, link):
            if group <= 1:
                return
            if label in placed:
                steps.append(placed_collective(label, operation, group, size, link, placed[label]))
                return
            installed = local if label == "within" else system.chips // local
            ports = peer_bundle_ports(link.ethernet, link.topology, link.links_per_chip, installed)
            time = alpha_beta(operation, size, group, link, ports_per_peer=ports)
            traversals = startup_traversals(operation, size, group, link, time["time_s"], ports_per_peer=ports)
            coefficient = link.energy_pj_per_bit
            energy = time["wire"] * BITS_PER_BYTE * PJ * coefficient if coefficient is not None else None
            field = f"links.{link.link}.energy_pj_per_bit" if link.link else f"system.{label}.energy_pj_per_bit"
            steps.append(LinkCost(label, time["time_s"], time["wire"], energy, field if energy is None else None,
                                  clock_messages=clock_rounds(operation, size, group, link), physical_link=link.link,
                                  traversals=traversals))

        if kind == "p2p":
            # Without a rank-coordinate pair, price the worst physical route.
            outside = interconnect if ranks > local else inside
            add("between" if ranks > local else "within", kind, ranks, payload, outside)
        elif ranks <= local:
            add("within", kind, ranks, payload, inside)
        elif ranks % local:
            raise EvaluationError(f"{ranks} collective ranks do not fill a {local}-rank package group")
        else:
            outer = ranks // local
            if kind == "all_reduce":
                add("within", "reduce_scatter", local, payload, inside)
                add("between", "all_reduce", outer, payload / local, interconnect)
                add("within", "all_gather", local, payload, inside)
            elif kind == "reduce_scatter":
                add("within", kind, local, payload, inside)
                add("between", kind, outer, payload / local, interconnect)
            elif kind == "all_gather":
                add("between", kind, outer, payload / local, interconnect)
                add("within", kind, local, payload, inside)
            elif kind == "all_to_all":
                raise EvaluationError("inter-package hierarchical all-to-all needs an explicit rank routing model")
            else:
                raise EvaluationError(f"unsupported hierarchical collective {kind!r}")
        self.last_source = self.model
        return steps

    def collective_time(self, op, nccl_bytes, npus, interconnect, system=None, stack=None):
        return total(c.seconds for c in self.link_costs(op, nccl_bytes, npus, interconnect, system, stack))


def register():
    _register_native_collective(Hierarchy.name, Hierarchy)


@dataclass(frozen=True)
class RingRound:
    path: LinkCost
    serialization_s: float
    injection_bytes: float
    energy_known: bool = True


def ring_round(hw, ic, payload, info):
    """One simultaneous send and receive at each ring endpoint.

    Use the first contiguous physical group. A two-rank group uses one
    duplex edge. Inter-package stripes share the same package port.
    """
    scope = info["ring_scope"]
    peers = info["group_size"]
    stripes = info["package_stripes"]
    hierarchy = hw.system.collective_hierarchy
    installed = hw.system.chips
    if hierarchy and scope == "direct":
        raise EvaluationError("workload.parallelism.dp: declare a package-local group for the hierarchical ring")
    if scope == "within":
        installed = hierarchy["ranks_per_package"]
        ic = Interconnect(**hierarchy["within"])
    elif scope == "between":
        installed //= hierarchy["ranks_per_package"]
    topo = ic.topology
    path = ic.link or topo or "interconnect"
    if topo not in ("ring", "fully_connected", "switch"):
        raise EvaluationError(f"workload.parallelism.dp: {path} needs explicit ring routes for topology {topo!r}")
    if not 1 < peers <= installed or (topo == "ring" and peers not in (2, installed)):
        raise EvaluationError(f"workload.parallelism.dp: {peers} active ranks cannot close a direct ring "
                              f"over {installed} installed ranks on {path}")
    ports = ic.links_per_chip
    required = 1 if topo == "switch" or installed == 2 else installed - 1 if topo == "fully_connected" else 2
    if not ports or ports < required or not ic.link_bandwidth_bytes_per_s or ic.latency_us is None:
        raise EvaluationError(f"workload.parallelism.dp: {path} requires {required} physical ports and declared rates")
    demand = payload * stripes
    clock_message = {"physical_link": ic.link, "clock_messages": ((payload, POINT_TO_POINT_ROUNDS),)}
    placed = hw.meta.get("fabric", {}).get("networks", {})
    label = ic.link.removeprefix("fabric_") if ic.link else ""
    network = placed.get(label)
    if network is not None and "directed_edges" not in network:
        network = None
    if network is not None:
        if topo == "switch":
            raise EvaluationError(f"workload.parallelism.dp: {path} needs assigned switch port routes")
        edges = []
        for rank in range(peers):
            peer = (rank + 1) % peers
            # The lowest numbered port selects one physical link even if several are installed.
            matching = [row for row in network["directed_edges"] if row["from_rank"] == rank and row["to_rank"] == peer]
            if not matching:
                raise EvaluationError(f"workload.parallelism.dp: {path} has no direct route from rank {rank} to {peer}")
            edges.append(min(matching, key=lambda row: (row["from_port"], row["to_port"])))
        if peers == 2:
            # Keep both directions on the same duplex edge.
            first = edges[0]
            edges[1] = next(row for row in network["directed_edges"]
                            if row["from_rank"] == first["to_rank"] and row["to_rank"] == first["from_rank"]
                            and row["from_port"] == first["to_port"] and row["to_port"] == first["from_port"])
        delivery = hw.meta.get("ethernet_delivery_rate_multipliers", {}).get(ic.link)
        if delivery is not None:
            edges = [{**edge, "endpoint_bytes_per_s": endpoint_rate_basis(
                edge["ethernet"], edge.get("endpoint_bytes_per_s")) * delivery}
                     for edge in edges]
        transfers = [(edge, demand) for edge in edges]
        directed = []
        seconds = max(phase_times(transfers, directed=directed))
        serial = _placed_serialization(transfers)
        scale = payload * BITS_PER_BYTE * PJ / peers
        endpoint = scale * sum(edge["endpoint_energy_pj_per_bit"] for edge in edges)
        energy = (scale * sum(edge["energy_pj_per_bit"] for edge in edges)
                  if all(edge["energy_pj_per_bit"] is not None for edge in edges) else None)
        missing = f"links.{ic.link}.energy_pj_per_bit" if energy is None else None
        return RingRound(LinkCost(path, seconds, payload, energy, missing_energy=missing,
                                  endpoint_energy_j=endpoint,
                                  clock_carriers=((payload, POINT_TO_POINT_ROUNDS, stripes,
                                                   (seconds, tuple(directed))),), **clock_message),
                         serial, demand, energy is not None)
    hops = 2 if topo == "switch" else 1
    # Every link of the port carries the transfer: a switched chip reaches its neighbour over all its links into the
    # fabric (as alpha_beta prices the other switch collectives), a direct one over the bundle joining the pair.
    links = ports if topo == "switch" else (ic.links_per_pair or 1) if topo == "fully_connected" else 1
    port_rate = ic.link_bandwidth_bytes_per_s * links
    from vlsr.ethernet import serialization_seconds

    model = hw.links.get(ic.link)
    mode = model.ethernet if model else ic.ethernet
    rate = model.endpoint_bytes_per_s if model else ic.endpoint_bytes_per_s
    rate = None if rate is None else rate * links
    serial = serialization_seconds(demand, port_rate, mode, drain=True, ports=links, endpoint_rate=rate)
    if model and model.shared_directions and (peers == 2 or topo == "switch"):
        serial *= 2
    arrival = serialization_seconds(demand, port_rate, mode, ports=links, endpoint_rate=rate) if mode else serial
    seconds = arrival + hops * ic.latency_us * US
    wire = payload * hops
    energy = None if ic.energy_pj_per_bit is None else wire * BITS_PER_BYTE * PJ * ic.energy_pj_per_bit
    return RingRound(LinkCost(path, seconds, wire, energy, **clock_message), serial, demand, energy is not None)
