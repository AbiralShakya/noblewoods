"""Adapt named package routes to rank-resolved expert exchanges."""

from collections import Counter

from noblewoods.evaluate import BITS_PER_BYTE, NS, PJ, US
from noblewoods.expert_collectives import ExchangeCost, ExpertFabric
from noblewoods.memory_completion import fabric_link_circuits, link_stage_gaps
from noblewoods.network_collectives import Routes, network_idle, switch_power_rows
from noblewoods.network_levels import effective_endpoint
from noblewoods.spec import Interconnect


class PackageExchange:
    require_delivery = True
    delivery = None

    def __init__(self, hardware, ranks, include_latency, exclude_terms):
        config = hardware.system.collective_hierarchy
        self.levels = config["levels"]
        self.order = config.get("rank_order") or tuple(range(hardware.system.chips))
        self.logical = {rank: index for index, rank in enumerate(self.order)}
        self.ranks = ranks
        self.endpoint = effective_endpoint(hardware, config["endpoint"])
        self.links = hardware.links
        self.use_static = "static_power" not in exclude_terms
        self.check_power = "power_limit" not in exclude_terms
        self.rank_idle_w = sum(network_idle(self.levels, self.links)[0].values()) if self.use_static else float()
        self.routes = Routes(self.levels, self.links, self.endpoint)
        self.splits = {}
        self.switches = {}
        self.interconnects = {}
        self.missing_energy = set()
        self.missing_latency = set()
        self.estimated_latency = set()
        self.tiers = {}
        for i, level in enumerate(self.levels):
            for role, tier in (("leaf", level.switch), ("spine", level.spine)):
                if tier is not None:
                    key = f"switch{i}{role}"
                    self.tiers[level.name, role] = key
                    self.switches[key] = tier
            self.interconnects[level.name] = self._interface(level.link, level.topology, level.ports)
            if level.uplink:
                self.interconnects[level.uplink] = self._interface(level.uplink, level.topology, level.uplinks)
            if include_latency:
                for name in filter(None, (level.link, level.uplink)):
                    opened, charged = link_stage_gaps(name, self.links[name].timing_unknown,
                                                      fabric_link_circuits(hardware, name))
                    self.missing_latency.update(opened)
                    self.estimated_latency.update(charged)

    def _interface(self, name, topology, ports):
        link = self.links[name]
        return Interconnect(topology=topology, link=name, links_per_chip=ports,
                            link_bandwidth_bytes_per_s=link.bandwidth_bytes_per_s, ethernet=link.ethernet,
                            endpoint_bytes_per_s=link.endpoint_bytes_per_s,
                            energy_pj_per_bit=link.energy_pj_per_bit, latency_us=link.latency_ns * NS / US)

    def switch_id(self, level, resource):
        parent, role, index = resource
        return f"{self.tiers[level, role]}-{parent}-{index}"

    def switch_power_failures(self, exchange, context):
        if not self.check_power or not any(tier.power_limit_w is not None for tier in self.switches.values()):
            return ()
        rows = {key: (name, role) for (name, role), key in self.tiers.items()}
        energy = {}
        for key, joules in exchange.energy_by_switch.items():
            tier, parent, index = key.split("-")
            name, role = rows[tier]
            energy[name, (int(parent), role, int(index))] = joules
        checks = switch_power_rows(self.levels, self.links, energy, exchange.seconds or float(True),
                                   use_static=self.use_static)
        return [f"{context}: network level {row['level']} {row['tier']} draws {row['power_w']:.4g} W "
                f"against its {row['power_limit_w']:g} W switch power limit" for row in checks
                if row["power_limit_w"] is not None and row["power_w"] > row["power_limit_w"]]

    def path(self, source, destination):
        return tuple(self.routes.path(self.order[source], self.order[destination]))

    def validate_tensor_groups(self, tp):
        # The dense expert timing adapter uses one bidirectional pair per group.
        ExpertFabric.validate_tensor_groups(self, tp) if tp > 2 else None

    def endpoint_power_bound(self, pairs):
        maximum = Counter()
        for source, destination in pairs:
            for level, _, _, path in self.path(source, destination):
                for port, edge in path:
                    if port.switch:
                        continue
                    nodes = self.rank_ends(edge) if port.wire else (edge,)
                    for node in nodes:
                        rank = self.logical[node]
                        maximum[rank] = max(maximum[rank], port.rate * port.energy * BITS_PER_BYTE * PJ)
                host = self.routes.endpoint_port(level)
                for rank in (source, destination):
                    maximum[rank] = max(maximum[rank], host.rate * host.energy * BITS_PER_BYTE * PJ)
        return maximum

    @staticmethod
    def rank_ends(edge):
        return tuple(n if type(n) is int else n[0] for n in edge if type(n) is int or len(n) == 1)

    def switch_buffer_bound(self, pairs, site, row_bytes, *, reverse):
        demand = Counter()
        for src, dst in pairs:
            for level, _, _, path in self.path(dst, src) if reverse else self.path(src, dst):
                for port, node in path:
                    if port.switch:
                        demand[self.switch_id(level.name, node)] += (
                            site.source_tokens * min(site.spec.top_k, site.experts_per_rank) * row_bytes)
        return demand

    def price(self, exchange):
        routes = Routes(self.levels, self.links, self.endpoint)
        messages = [(self.order[src], self.order[dst], size)
                    for (src, dst), size in exchange.bytes_by_pair.items() if src != dst and size]
        costs = routes.empty_costs()
        routes.packets(messages, self.ranks, costs)
        endpoints, delivery, switch_energy = Counter(), Counter(), Counter()
        wire, fabrics, sent, received = Counter(), Counter(), Counter(), Counter()
        names = {name: level.name for level in self.levels for name in (level.link, level.uplink) if name}
        for cost in costs.values():
            endpoints.update({self.logical[rank]: energy for rank, energy in cost.rank_wire_energy.items()})
            delivery.update({self.logical[rank]: energy for rank, energy in cost.rank_work_energy.items()})
            switch_energy.update({self.switch_id(level, node): energy
                                  for (level, node), energy in cost.physical_switch_energy.items()})
            for (port, nodes), payload in cost.resource_bytes.items():
                if port.wire:
                    def label(node):
                        if type(node) is int or len(node) == 1:
                            return self.logical[node if type(node) is int else node[0]]
                        return self.switch_id(names[port.name], node)

                    edge = tuple(map(label, nodes))
                    wire[(port.name, *edge)] += payload
                    fabrics[port.name] += payload
        for src, dst, size in messages:
            sent[self.logical[src]] += size
            received[self.logical[dst]] += size
        occupancy = {self.switch_id(level, node): peak for (level, role, node), peak in routes.buffer_peaks.items()
                     if role in ("leaf", "spine")}
        seconds = sum(cost.seconds for cost in costs.values())
        combined = endpoints + delivery
        return ExchangeCost(seconds, dict(wire), dict(endpoints), dict(switch_energy), dict(combined),
                            dict(combined), {}, occupancy, dict(fabrics), dict(sent), dict(received), seconds,
                            float(), "ordered package-network stages" if wire else None, float(), seconds, dict(delivery))
