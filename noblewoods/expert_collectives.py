"""Directed, fluid cut-through collectives for expert dispatch and return."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

from noblewoods.backends.builtin import default_dims
from noblewoods.clock_domains import link_handoff_charges, link_handoffs
from noblewoods.evaluate import BITS_PER_BYTE, NS, PJ, US, resolved_interconnect
from noblewoods.expert_network_inputs import SwitchForwarding, exchange_inputs
from noblewoods.ir import RankExchange
from noblewoods.memory_completion import fabric_link_circuits, link_stage_gaps
from noblewoods.mappers import EvaluationError
from noblewoods.routed_pipeline import MeshPlacement
from noblewoods.spec import Interconnect
from workloads.expert_routing import FIELD


@dataclass(frozen=True)
class ExchangeCost:
    seconds: float
    wire_bytes: dict
    energy_by_rank: dict
    energy_by_switch: dict
    endpoint_energy_lower_bound_j: dict
    endpoint_energy_upper_bound_j: dict
    undivided_rank_energy_j: dict
    switch_buffer_bytes: dict
    wire_by_fabric: dict
    injected_by_rank: dict
    ejected_by_rank: dict
    service_seconds: float
    propagation_seconds: float
    binding: str | None
    delivery_seconds: float
    active_seconds: float
    delivery_energy_by_rank: dict


class ExpertFabric:
    """Map contiguous active rank IDs to the declared flat or striped fabric."""

    def __init__(self, hw, ranks, *, enabled=True, include_latency=True, require_delivery=False):
        self.hardware = hw
        self.ranks = ranks
        hierarchy = hw.system.collective_hierarchy
        fabric = hw.meta.get("fabric", {})
        self.local = hierarchy["ranks_per_package"] if hierarchy else fabric.get("ranks_per_package", 1)
        self.installed = hw.system.chips
        self.interconnects = {}
        self.splits = {}
        self.switches = {}
        self.input_fields = {}
        self.include_latency = include_latency
        self.hw = hw
        self.links = hw.links
        self.require_delivery = require_delivery
        host = next((die["name"] for die in fabric.get("dies", ()) if die["role"] == "logic"), None)
        delivery = fabric.get("controller_routes", {}).get(host, {}).get("link")
        self.delivery = hw.links.get(delivery)
        self.missing_latency = set()
        self.estimated_latency = set()
        self.missing_energy = set()
        primary = resolved_interconnect(hw)
        if fabric.get("wafer_stitch"):
            raise EvaluationError(f"{FIELD}: wafer stitching needs an explicit expert route and buffer layout")
        if self.local > 1:
            self.interconnects["within"] = Interconnect(**hierarchy["within"]) if hierarchy else primary
            if ranks > self.local and ranks % self.local:
                raise EvaluationError(f"{FIELD}: active ranks must occupy whole packages for hierarchical expert routing")
        if self.installed > self.local:
            self.interconnects["between"] = primary
        self.mesh = None
        for name, ic in self.interconnects.items():
            size = self.local if name == "within" else self.installed // self.local
            active = min(ranks, self.local) if name == "within" else math.ceil(ranks / self.local)
            field = (f"hardware.system.{name}" if fabric else
                     "system.collective_hierarchy.within" if hierarchy and name == "within" else "system.interconnect")
            self.input_fields[name] = field
            split, switch = exchange_inputs(ic.topology, ic.endpoint_energy_split, ic.switch_forwarding, field)
            if not enabled:
                continue
            if split is not None:
                self.splits[name] = split
            if switch is not None:
                self.switches[name] = switch
            if ic.link in hw.links and hw.links[ic.link].shared_directions:
                raise EvaluationError(f"{FIELD}: expert exchange requires separate directions on links.{ic.link}")
            if ic.topology in ("mesh2d", "torus2d") and self.local == 1 and name == "between":
                dims = default_dims(self.installed, ic.topology) if ic.dims is None else ic.dims
                if (len(dims) != 2 or any(type(size) is not int or size < 1 for size in dims)
                        or math.prod(dims) != self.installed):
                    raise EvaluationError(f"{field}.dims: coordinate mesh dimensions must cover the installed ranks")
                self.mesh = MeshPlacement(tuple(dims), *dims, ic.topology == "torus2d")
                degree = sum(min(n - 1, 2) for n in dims)
            elif ic.topology in ("switch", "ring", "fully_connected"):
                if ic.topology == "fully_connected":
                    degree = size - 1
                else:
                    degree = 1
                if ic.topology == "ring" and ic.links_per_chip == 1 and 1 < active < size:
                    raise EvaluationError(f"{FIELD}: use all {name} ring ranks when only one port per rank is installed")
            else:
                raise EvaluationError(f"{FIELD}: {name} topology {ic.topology!r} has no expert route model")
            if not ic.link_bandwidth_bytes_per_s or not ic.links_per_chip or ic.links_per_chip < degree:
                raise EvaluationError(f"{field}: {name} needs physical link bandwidth "
                                      f"and at least {degree} ports per chip for {ic.topology}")

    def check_path_evidence(self, name):
        ic = self.interconnects[name]
        link = self.links.get(ic.link)
        field = f"links.{ic.link}" if ic.link else self.input_fields[name]
        if ic.energy_pj_per_bit is None:
            self.missing_energy.add(f"{field}.energy_pj_per_bit")
        if self.include_latency:
            if ic.latency_us is None:
                self.missing_latency.add(f"{field}.{'latency_ns' if link else 'latency_us'}")
            if link:
                self.link_gaps(link)

    def link_gaps(self, link):
        """List the open and the charged estimated stages of a link the exchange crosses."""
        opened, charged = link_stage_gaps(link.name, link.timing_unknown, fabric_link_circuits(self.hw, link.name))
        self.missing_latency.update(opened)
        self.estimated_latency.update(charged)

    def validate_tensor_groups(self, tp):
        if tp == 1:
            return
        if tp != 2:
            raise EvaluationError(f"{FIELD}: workload.parallelism.tp must be 1 or 2 for priced tensor collectives")
        if self.mesh or (tp % self.local and self.local % tp):
            raise EvaluationError(f"{FIELD}: use tp=1 on a coordinate mesh or align TP groups with package boundaries")
        for label, group, installed in (("within", min(tp, self.local), self.local),
                                         ("between", tp // self.local, self.installed // self.local)):
            if group > 1 and self.interconnects[label].topology == "switch":
                raise EvaluationError(f"{FIELD}: dense TP on the {label} switch needs switch-aware collective pricing; "
                                      "choose TP groups that stay off the switch")
            if not 1 < group < installed:
                continue
            link = self.interconnects[label]
            if link.topology == "ring" and (group != 2 or link.links_per_chip == 1):
                raise EvaluationError(f"{FIELD}: a TP group on the {label} ring must fill the ring "
                                      "or use adjacent pairs with separate ports")

    def _flat(self, name, src, dst, count, physical, switch):
        if src == dst:
            return ()
        topo = self.interconnects[name].topology
        if topo == "switch":
            return ((name, physical(src), switch), (name, switch, physical(dst)))
        if topo == "fully_connected":
            return ((name, physical(src), physical(dst)),)
        if self.mesh and name == "between":
            width = self.mesh.dims[0]
            start, end = (src % width, src // width), (dst % width, dst // width)
            return tuple((name, a[1] * width + a[0], b[1] * width + b[0]) for a, b in self.mesh.path(start, end))
        distance = (dst - src) % count
        partial = ((self.ranks < self.installed and name == "between")
                   or (self.ranks < self.local and name == "within"))
        if self.interconnects[name].links_per_chip == 1:
            step = 1
        elif partial:
            step = 1 if dst > src else -1
        else:
            step = 1 if distance <= count - distance else -1
        route = []
        while src != dst:
            nxt = (src + step) % count
            route.append((name, physical(src), physical(nxt)))
            src = nxt
        return tuple(route)

    def path(self, source, destination):
        pkg_src, stripe = divmod(source, self.local)
        pkg_dst, lane_dst = divmod(destination, self.local)
        route = self._flat("between", pkg_src, pkg_dst, self.installed // self.local,
                           lambda p: p * self.local + stripe, f"between-switch-{stripe}")
        if stripe != lane_dst:
            route += self._flat("within", stripe, lane_dst, self.local,
                                lambda i: pkg_dst * self.local + i, f"within-switch-{pkg_dst}")
        for name, _, relay in route[:-1]:
            if isinstance(relay, int):
                raise EvaluationError(f"{FIELD}: route {source} -> {destination} through rank {relay} needs "
                                      f"endpoint, on-die and buffer forwarding costs on {self.input_fields[name]}; "
                                      "choose a layout with direct paths or a characterized switch")
        for name in self._switches_on(route).values():
            if name not in self.switches:
                SwitchForwarding.parse(None, f"{self.input_fields[name]}.switch_forwarding")
        for name, _, _ in route:
            self.check_path_evidence(name)
        if route and self.require_delivery:
            delivery = self.delivery
            if delivery is None or not delivery.bandwidth_bytes_per_s or delivery.energy_pj_per_bit is None:
                raise EvaluationError(f"{FIELD}: {source} -> {destination} requires a rated "
                                      "hardware controller-to-bank route for port-client delivery")
            if self.include_latency:
                if delivery.latency_ns is None:
                    self.missing_latency.add(f"links.{delivery.name}.latency_ns")
                self.link_gaps(delivery)
        return route

    def _edge_bandwidth(self, name):
        ic = self.interconnects[name]
        if ic.topology == "switch":
            return ic.chip_bandwidth_bytes_per_s
        if ic.topology == "fully_connected":
            peers = (self.local if name == "within" else self.installed // self.local) - 1
            return (int(ic.links_per_chip) // peers) * ic.link_bandwidth_bytes_per_s
        return ic.link_bandwidth_bytes_per_s

    def _serialization(self, name, amount, rate, *, switch=False):
        seconds = amount / rate
        if not math.isfinite(seconds):
            field = self.input_fields[name]
            quantity = "switch_forwarding.bandwidth_bytes_per_s" if switch else (
                "lane_gbps" if field.startswith("hardware.system.") else "link_bandwidth_bytes_per_s")
            raise EvaluationError(f"{field}.{quantity}: "
                                  f"service for {amount:g} B exceeds the numeric range")
        return seconds

    def endpoint_power_bound(self, pairs):
        """Upper bound from saturating every reachable directed leg at once."""
        edges = dict.fromkeys(edge for src, dst in pairs for edge in self.path(src, dst))
        watts = defaultdict(float)
        attached_rates = defaultdict(float)
        for name, src, dst in edges:
            power = self._edge_bandwidth(name) * (self.interconnects[name].energy_pj_per_bit or 0.0) * BITS_PER_BYTE * PJ
            for rank, share in zip((src, dst), self._endpoint_shares(name, upper=True)):
                if isinstance(rank, int):
                    watts[rank] += power * share
                    attached_rates[rank] += self._edge_bandwidth(name)
        if self.delivery:
            for rank, offered in attached_rates.items():
                watts[rank] += (min(offered, self.delivery.bandwidth_bytes_per_s) *
                                self.delivery.energy_pj_per_bit * BITS_PER_BYTE * PJ)
        return dict(watts)

    def _endpoint_shares(self, name, *, upper):
        split = self.splits.get(name)
        return (split.tx_fraction, 1 - split.tx_fraction) if split else (float(upper), float(upper))

    @staticmethod
    def _switches_on(path):
        return {dst: name for name, _, dst in path if isinstance(dst, str)}

    def switch_buffer_bound(self, pairs, site, row_bytes, *, reverse):
        """Bound one reserved row per forwarded assignment on each reachable switch."""
        if not self.switches:
            return {}
        by_owner = Counter()
        for src, dst in pairs:
            path = self.path(dst, src) if reverse else self.path(src, dst)
            for switch in self._switches_on(path):
                by_owner[switch, src] += min(site.spec.top_k, site.experts_per_rank)
        bounds = Counter()
        for (switch, _), rows_per_token in by_owner.items():
            bounds[switch] += min(rows_per_token, site.spec.top_k * site.expert_tp) * site.source_tokens * row_bytes
        return dict(bounds)

    def price(self, exchange: RankExchange):
        """Keep each route at its admitted rate for one window. Charge every directed leg.

        The admitted rate is proportional to each message's payload. Pipeline fill adds
        the longest path latency. A switch reserves all the payload it forwards
        in the window, allowing it to absorb the full admitted burst.
        """
        load = Counter()
        out, incoming = Counter(), Counter()
        injection, ejection = Counter(), Counter()
        forwarded = Counter()
        switch_fabrics = {}
        wire_latency = path_latency = 0.0
        crossings = []
        flights = {}
        clocked = bool(self.hardware.meta.get("_clock_bridges"))
        # Each remote route crosses the shared controller path at both ranks.
        delivery_delay = (2 * (self.delivery.latency_ns or 0.0) * NS
                          if self.include_latency and self.delivery else 0.0)
        for (src, dst), amount in exchange.bytes_by_pair.items():
            if src == dst or not amount:
                continue
            path = self.path(src, dst)
            injection[src] += amount
            ejection[dst] += amount
            out[path[0][0], src] += amount
            incoming[path[-1][0], dst] += amount
            if clocked:
                first = self.interconnects[path[0][0]].link
                last = self.interconnects[path[-1][0]].link
                launch = link_handoffs(self.hardware, first, outgoing=amount, directed=True)
                capture = link_handoffs(self.hardware, last, incoming=amount, directed=True)
                crossings.append((src, launch, dst, capture, amount))
            load.update({edge: amount for edge in path})
            switches = self._switches_on(path)
            switch_fabrics.update(switches)
            forwarded.update({switch: amount for switch in switches})
            if self.include_latency:
                propagation = math.fsum((self.interconnects[name].latency_us or 0.0) * US for name, _, _ in path)
                forwarding = math.fsum(self.switches[name].latency_ns * NS for name in switches.values())
                wire_delay = propagation + forwarding
                wire_latency = max(wire_latency, wire_delay)
                flight = wire_delay + delivery_delay
                path_latency = max(path_latency, flight)
                if clocked:
                    flights[src, dst] = flight

        link_s = max((self._serialization(name, amount, self._edge_bandwidth(name))
                      for (name, _, _), amount in load.items()), default=float())
        injection_s = max((self._serialization(name, amount, self.interconnects[name].chip_bandwidth_bytes_per_s)
                           for (name, _), amount in out.items()), default=float())
        ejection_s = max((self._serialization(name, amount, self.interconnects[name].chip_bandwidth_bytes_per_s)
                          for (name, _), amount in incoming.items()), default=float())
        switch_s = max((self._serialization(name, amount, self.switches[name].bandwidth_bytes_per_s, switch=True)
                        for switch, amount in forwarded.items() for name in (switch_fabrics[switch],)), default=float())
        service, binding = max(((link_s, "directed links"), (injection_s, "injection"),
                                (ejection_s, "ejection"), (switch_s, "switch forwarding")), key=lambda item: item[0])
        energy = defaultdict(float)
        switch_energy = defaultdict(float)
        endpoint_lower = defaultdict(float)
        endpoint_upper = defaultdict(float)
        undivided = defaultdict(float)
        by_fabric = defaultdict(float)
        for (name, src, dst), amount in load.items():
            by_fabric[name] += amount
            cost = amount * ((self.interconnects[name].energy_pj_per_bit or 0.0) * PJ * BITS_PER_BYTE)
            if name in self.splits:
                for endpoint, share in zip((src, dst), self._endpoint_shares(name, upper=False)):
                    (energy if isinstance(endpoint, int) else switch_energy)[endpoint] += cost * share
                    if isinstance(endpoint, int):
                        endpoint_lower[endpoint] += cost * share
            else:
                # Attribute unsplit energy for reporting only. The cap sees the full range.
                energy[src if isinstance(src, int) else dst] += cost
                if isinstance(src, int) and isinstance(dst, int) and cost:
                    undivided[tuple(sorted((src, dst)))] += cost
            for endpoint, share in zip((src, dst), self._endpoint_shares(name, upper=True)):
                if isinstance(endpoint, int):
                    endpoint_upper[endpoint] += cost * share
        for switch, amount in forwarded.items():
            switch_energy[switch] += amount * (self.switches[switch_fabrics[switch]].energy_pj_per_bit * PJ * BITS_PER_BYTE)
        delivery_service = 0.0
        delivery_energy = {}
        if load and self.delivery:
            # All streams use the same window; TX and RX time-share the
            # bank-facing conductors, so each rank bills their sum.
            for rank in injection.keys() | ejection.keys():
                volume = injection[rank] + ejection[rank]
                delivery_service = max(delivery_service, volume / self.delivery.bandwidth_bytes_per_s)
                delivery_energy[rank] = volume * self.delivery.energy_pj_per_bit * BITS_PER_BYTE * PJ
                endpoint_lower[rank] += delivery_energy[rank]
                endpoint_upper[rank] += delivery_energy[rank]
        active_seconds = max(service, delivery_service)
        if delivery_service > service:
            binding = "on-die delivery"
        if crossings:
            window = {}
            for src, _, dst, _, _ in crossings:
                elapsed = active_seconds + flights.get((src, dst), 0.0)
                window[src, dst] = (elapsed, active_seconds, elapsed)
            delays, by_rank, fifo_bound = link_handoff_charges(self.hardware, crossings, window, serial_by_rank=True)
            crossing_service = sum(delays.values())
            for rank, components in by_rank.items():
                cost = sum(components.values())
                if cost:
                    delivery_energy[rank] = delivery_energy.get(rank, float()) + cost
                    endpoint_lower[rank] += cost
                    endpoint_upper[rank] += cost
            if crossing_service:
                active_seconds += crossing_service
                delivery_service += crossing_service
                if fifo_bound or crossing_service >= service:
                    binding = "clock handoff"
        return ExchangeCost(active_seconds + path_latency, dict(load), dict(energy),
                            dict(switch_energy), dict(endpoint_lower), dict(endpoint_upper), dict(undivided),
                            dict(forwarded), dict(by_fabric), dict(injection), dict(ejection), service, wire_latency,
                            binding if load else None, delivery_service + (delivery_delay if load else 0.0), active_seconds,
                            delivery_energy)
