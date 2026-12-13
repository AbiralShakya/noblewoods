"""Serial execution of independent dense shards on a user-selected physical rank."""

from collections import Counter
from dataclasses import dataclass
from math import ceil

from noblewoods.mappers.base import CapacityError, LevelTraffic, level_capacity


@dataclass(frozen=True)
class RankExecution:
    sources: tuple[int, ...]
    target: int
    phases: tuple
    paths: dict
    endpoint_bytes: dict
    mailbox_bytes: dict
    relay_bytes: dict
    wire_seconds: float
    wire_joules: float
    clock_seconds: dict
    clock_energy: dict
    missing_energy: frozenset

    @property
    def copied_sources(self):
        return tuple(source for source in self.sources if source != self.target)

    def receipt(self):
        return {
            "executed_shards": [{"source": source, "destination": self.target} for source in self.sources],
            "wire_seconds": self.wire_seconds,
            "clock_crossings_seconds": self.clock_seconds,
            "wire_bytes": sum(row["wire_bytes"] for row in self.paths.values()),
            "endpoint_bytes_by_tier": self.endpoint_bytes,
            "mailbox_bytes_by_tier": self.mailbox_bytes,
            "relay_bytes_by_rank": self.relay_bytes,
            "directed_paths": self.paths,
        }


def plan(network, sources, target, op, homes, constraint):
    """Send required operands, execute one shard, and send its writes home."""
    from noblewoods.evaluate import BITS_PER_BYTE, PJ

    phases = {}
    reserve = Counter()
    for access in op.accesses:
        name = access.tensor.name
        home = homes[name]
        if home.owner or home.scope == "per_package":
            raise constraint.error(f"rank: {name!r} needs a rank-local endpoint for {home.name!r}")
        for direction, amount in (("read", access.read_bytes), ("write", access.write_bytes)):
            if not amount:
                continue
            # A repeated read can be served from one transferred backing
            # allocation. Writes must identify a complete dense result.
            amount = min(amount, access.tensor.bytes)
            if amount != access.tensor.bytes:
                raise constraint.error(f"rank: {name!r} requires an explicit byte range for a partial {direction}")
            granule = home.access_granularity_bytes or 1
            flows = phases.setdefault(direction, {})
            flows.setdefault(home.name, {})[name] = amount
            reserve[home.name, name] = ceil(amount / granule) * granule

    endpoints = {}
    copies_needed = sum(rank != target for rank in sources)
    for tiers in phases.values():
        for tier, operands in tiers.items():
            endpoint = endpoints.setdefault(tier, {"read": float(), "write": float()})
            for direction in endpoint:
                endpoint[direction] += sum(operands.values()) * copies_needed
    paths = {}
    relays = {}
    clock_seconds, clock_energy = Counter(), Counter()
    seconds = joules = float()
    missing = set()
    mailbox = Counter()
    for (tier, _), size in reserve.items():
        mailbox[tier] += size
    for source in sources:
        if source == target:
            continue
        for verb, tiers in phases.items():
            amount = sum(size for operands in tiers.values() for size in operands.values())
            left, right = (source, target) if verb == "read" else (target, source)
            if isinstance(network, PackageRankTransport):
                delay, energy, wire = network.move(left, right, amount)
                seconds += delay
                joules += energy
                for name, row in wire:
                    _add_path(paths, name, row)
                continue
            route = network.point_to_point(left, right, amount)
            seconds += route.seconds
            clock_seconds.update(route.clock_seconds)
            clock_energy.update(route.clock_energy)
            for edge, size, delay in route.transfers:
                row = network.edges[edge]
                label = f"rank_move:{network.label(edge[0])}>{network.label(edge[1])}"
                cost = row["energy_pj_per_bit"]
                if cost is None:
                    missing.add(row["missing_energy"])
                energy = size * (cost or float()) * BITS_PER_BYTE * PJ
                energy += size * row["endpoint_energy_pj_per_bit"] * BITS_PER_BYTE * PJ
                joules += energy
                _add_path(paths, label, {
                    "from_rank": edge[0], "to_rank": edge[1], "from": network.label(edge[0]),
                    "to": network.label(edge[1]), "wire_bytes": size, "seconds": delay,
                    "energy_j": energy if cost is not None else None,
                    **{field: row[field] for field in ("level", "installed_bytes_per_s", "endpoint_bytes_per_s",
                                                      "effective_bytes_per_s", "binding")},
                })
            for relay, size, _, energy, _ in route.relays:
                if relay not in network.switches:
                    relays[relay] = max(relays.get(relay, float()), size)
                if energy is None:
                    missing.add("hardware.system.switch_forwarding.energy_pj_per_bit")
                else:
                    joules += energy
    copies = []
    for tiers in phases.values():
        for direction in ("read_bytes", "write_bytes"):
            copies.append({tier: {name: LevelTraffic(**{direction: size}) for name, size in operands.items()}
                           for tier, operands in tiers.items()})
    return RankExecution(sources, target, tuple(copies), paths, endpoints, dict(mailbox), relays,
                         seconds, joules, dict(clock_seconds), dict(clock_energy), frozenset(missing))


def _add_path(paths, name, route):
    if name not in paths:
        paths[name] = route
        return
    path = paths[name]
    path["wire_bytes"] += route["wire_bytes"]
    path["seconds"] += route["seconds"]
    if path["energy_j"] is not None:
        path["energy_j"] += route["energy_j"]


class PackageRankTransport:
    """Price a rank move on the named package network's physical endpoints."""

    def __init__(self, hw, groups):
        from noblewoods.network_collectives import Routes
        from noblewoods.network_levels import effective_endpoint

        config = hw.system.collective_hierarchy
        self.routes = Routes(config["levels"], hw.links, effective_endpoint(hw, config["endpoint"]))
        self.stage_of = {rank: stage for stage, group in enumerate(groups) for rank in group}
        self.active = self.stage_of.keys()

    def move(self, source, target, amount):
        from noblewoods.evaluate import BITS_PER_BYTE, PJ

        costs = self.routes.empty_costs()
        self.routes.packets(((source, target, amount),), 1, costs)
        paths = []
        for cost in costs.values():
            for (port, edge), size in cost.resource_bytes.items():
                if not port.wire:
                    continue
                endpoints = tuple(node if type(node) is int else node[0] if len(node) == 1 else
                                  "/".join(map(str, node)) for node in edge)
                a, b = endpoints
                paths.append((f"rank_move:{port.name}:{a}>{b}", {
                    "from_rank": a, "to_rank": b, "from": str(a), "to": str(b),
                    "level": port.name, "wire_bytes": size,
                    "seconds": size / port.rate + port.latency,
                    "energy_j": size * BITS_PER_BYTE * PJ * port.energy, "effective_bytes_per_s": port.rate,
                }))
        return sum(cost.seconds for cost in costs.values()), sum(cost.energy_j for cost in costs.values()), paths


def rank_transport(hw, parallelism, groups):
    if hw.system.collective_hierarchy.get("levels"):
        return PackageRankTransport(hw, groups)
    from noblewoods.pipeline_network import PipelineNetwork

    return PipelineNetwork(hw, parallelism, groups)


def pipeline_context(hw, parallelism, groups, stage_rules, *, network=None):
    """Use the pipeline's reserved ranks and installed transport for operation moves."""
    if not stage_rules or not any("rank" in rule and group != (rule["rank"],)
                                  for group, entries in zip(groups, stage_rules, strict=True)
                                  for _, rule, _, _ in entries):
        return None
    return network if network is not None else rank_transport(hw, parallelism, groups)


def validate_pipeline_storage(network, reports, spare_bytes=None):
    if network is None:
        return
    for stage, report in enumerate(reports):
        levels = {level.name: level for level in report.levels}
        for op, decision in report.provenance.get("mapping_decisions", {}).items():
            move = decision.get("rank_execution")
            if move is None:
                continue
            target = move["executed_shards"][0]["destination"]
            required = {target: {tier: levels[tier].reserved_scratch_bytes
                                 for tier in move["mailbox_bytes_by_tier"]}}
            for rank, amount in move["relay_bytes_by_rank"].items():
                tier = network.local_memory.name
                buffers = required.setdefault(rank, {})
                buffers[tier] = buffers.get(tier, float()) + amount
            for rank, claims in required.items():
                owner = network.stage_of.get(rank)
                if owner is None:
                    tier = network.local_memory
                    if claims[tier.name] > level_capacity(network.hw, tier):
                        raise CapacityError(f"options.mapper_options.constraints: rank move for {op!r} "
                                            f"needs {claims[tier.name]:g} B of relay storage at rank {rank}")
                    if spare_bytes is not None:
                        spare_bytes[rank] = max(spare_bytes[rank], claims[tier.name])
                    continue
                if owner == stage:
                    continue
                for level in reports[owner].levels:
                    extent = (level.used_bytes + level.reserved_scratch_bytes
                              + level.reserved_staging_bytes + claims.get(level.name, float()))
                    if extent > level.capacity_bytes:
                        raise CapacityError(f"options.mapper_options.constraints: rank move for {op!r} "
                                            f"needs {extent:g} B at rank {rank} in {level.name}; "
                                            f"the tier has {level.capacity_bytes:g} B")
