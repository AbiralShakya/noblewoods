"""Bind collective topology to placed port pairs before pricing transport."""

from collections import defaultdict
from itertools import combinations
from math import isclose, prod

from noblewoods.backends.builtin import default_dims
from noblewoods.floorplan import EPS, FIELD, distance
from noblewoods.floorplan_routes import parallel_sources

_NS = 1e-9


def _port_branches(edge):
    for side, direction in (("from", "send"), ("to", "receive")):
        for branch in edge[f"{side}_branches"]:
            group = "shared" if branch["shared_directions"] else direction
            yield (edge[f"{side}_rank"], edge[f"{side}_port"], branch["to"], group), branch, direction


def port_loads(transfers):
    """Count bytes at each physical branch, keyed by rank, port and direction set."""
    loads = {}
    for edge, amount in transfers:
        for key, branch, direction in _port_branches(edge):
            load = loads.setdefault(key, {"bytes": float(), "rate": branch["bandwidth_bytes_per_s"],
                                          "capture_s": float()})
            load["bytes"] += amount * branch["source_share"]
            if direction == "receive":
                load["capture_s"] = branch["latency_ns"] * _NS
    return loads


def shared_wire_id(link, a, ap, b, bp):
    first, last = sorted(((a, ap), (b, bp)))
    return f"{link}:{first[0]}/{first[1]}~{last[0]}/{last[1]}"


def wire_loads(transfers):
    """Collect occupancy by directed lane set or shared physical conductor."""
    loads = {}
    for edge, amount in transfers:
        shared = edge.get("shared_wire")
        key = shared if shared is not None else (edge["from_rank"], edge["to_rank"])
        rate = edge["installed_bytes_per_s"] if shared is not None else edge["effective_bytes_per_s"]
        load = loads.setdefault(key, {"bytes": 0.0, "rate": rate})
        load["bytes"] += amount
    return loads


def phase_times(transfers, *, include_hop_flight=True, directed=None):
    """Drain both directional streams through the occupied on-die port branches.

    External flight can hide port work. Each receiving branch can close its
    final capture only after its send and receive streams have both drained.
    When requested, record each transfer's elapsed time, directed serialization,
    and the completion bound from its wire and any shared ports.
    """
    from noblewoods.ethernet import serialization_seconds

    loads = port_loads(transfers)
    wire = wire_loads([(edge, amount) for edge, amount in transfers if "shared_wire" in edge])
    per_edge = []
    for edge, amount in transfers:
        serialization = serialization_seconds(amount, edge["effective_bytes_per_s"], edge.get("ethernet"),
                                              drain=not include_hop_flight, endpoint_rate=edge.get("endpoint_bytes_per_s"))
        flight = edge["latency_ns"] * _NS if include_hop_flight else 0.0
        seconds = serialization
        if "shared_wire" in edge:
            load = wire[edge["shared_wire"]]
            hold = load["bytes"] / load["rate"]
            seconds = max(seconds, hold)
        seconds += flight
        wire_elapsed = seconds
        own_elapsed = serialization + flight
        for key, branch, direction in _port_branches(edge):
            load = loads[key]
            port_time = load["bytes"] / load["rate"]
            seconds = max(seconds, port_time + load["capture_s"])
            if directed is not None:
                own_port = amount * branch["source_share"] / load["rate"]
                capture = branch["latency_ns"] * _NS if direction == "receive" else 0.0
                own_elapsed = max(own_elapsed, own_port + capture)
                if branch["shared_directions"]:
                    wire_elapsed = max(wire_elapsed, port_time + load["capture_s"])
        if directed is not None:
            directed.append((own_elapsed, serialization, wire_elapsed))
        per_edge.append(seconds)
    return per_edge


def port_pairs(topology, count, *, dual_ring=False, ports_per_peer=1):
    """Undirected edges in physical rank order, with each endpoint's port slot."""
    if topology == "switch":
        return
    if topology == "fully_connected":
        for a, b in combinations(range(count), 2):
            for port in range(ports_per_peer):
                yield a, (b - 1) * ports_per_peer + port, b, a * ports_per_peer + port, 0
        return
    dims = default_dims(count, topology)
    port = 0
    for axis, length in enumerate(dims):
        if length < 2:
            continue
        stride = prod(dims[:axis])
        paired_ports = length > 2 or dual_ring
        for rank in range(count):
            coordinate = rank // stride % length
            if coordinate < length - 1:
                peer = rank + stride
            elif topology == "mesh2d" or not paired_ports:
                continue
            else:
                peer = rank - (length - 1) * stride
            yield rank, port, peer, port + paired_ports, axis
        port += min(2, length - 1)


def network_lengths(placement):
    """Resolve lateral package lengths and leave unplaced board traces scalar."""
    from noblewoods.fabric import _minimum_ports, layout_default

    system = placement.data["system"]
    for name in ("within", "between"):
        if not (network := system.get(name)):
            continue
        host = network["host"]
        ports = placement.blocks[host]
        key = "reach_mm" if "reach_mm" in network else "length_mm"
        path = f"system.{name}.{key}"
        if name == "within" and network["topology"] == "switch":
            raise ValueError(f"{FIELD}.package: a placed within-package switch needs explicit switch placement and pricing")
        if name == "between":
            placement.use_length(network, key, path, None, geometry=False)
            continue
        source = placement.use_length(network, key, path, None)
        lengths = []
        gap = layout_default("interposer_device_clearance_mm", "mm")
        required = _minimum_ports(network["topology"], len(placement.ranks))
        if network["links_per_chip"] < required:
            raise ValueError(f"hardware.system.{name}.links_per_chip: topology requires at least {required} ports")
        for a, ap, b, bp, _ in port_pairs(network["topology"], len(placement.ranks)):
            start, end = (f"collective/{name}/{slot}" for slot in (ap, bp))
            left, right = (placement.ranks[rank][0][host] for rank in (a, b))
            if left.z != right.z or left.rect.clearance(right.rect) < gap - EPS:
                raise ValueError(f"{FIELD}.package: collective ranks {a} and {b} need a common layer and die clearance")
            start_xy = left.pin(ports[start].edge_pin())
            end_xy = right.pin(ports[end].edge_pin())
            length = distance(start_xy, end_xy)
            lengths.append(length)
            placement.records.append({"family": "collective package", "host": host,
                                      "from": f"rank/{a}/{start}", "to": f"rank/{b}/{end}",
                                      "ranks": (a, b), "ports": (ap, bp), "from_mm": start_xy, "to_mm": end_xy,
                                      "length_mm": length, "package": True, "link": f"fabric_{name}",
                                      "length_source": source})
        if lengths:
            # Validate every physical edge's reach via the longest one. Per-edge
            # propagation is restored when the placed endpoint legs are attached.
            network[key] = max(lengths)


def apply_network_wires(placement, links, fabric):
    from noblewoods.fabric import _sku, attachment_length
    from noblewoods.link_endpoint import propagation_velocity

    system = placement.data["system"]
    for name, network in fabric.items():
        decl = system[name]
        link_name = network["link"]
        link = links[link_name]
        groups = defaultdict(list)
        for row in placement.records:
            if row["family"] == "collective endpoint" and row["link"] == link_name:
                groups[int(row["from"].rsplit("/", 1)[1])].append(row)
        ports = {slot: parallel_sources(rows) for slot, rows in groups.items()}
        branches = {slot: [{"to": row["to"], "source_share": row["source_share"],
                            "bandwidth_bytes_per_s": row["bandwidth_bytes_per_s"],
                            "latency_ns": row["latency_ns"],
                            "shared_directions": row["link_model"]["shared_directions"]}
                           for row in rows if row["lane_count"]] for slot, rows in groups.items()}
        medium = _sku(decl["attachment"], "attachments")
        key = "reach_mm" if "reach_mm" in decl else "length_mm"
        length, _ = attachment_length(medium, decl, f"hardware.system.{name}", field=key)
        from noblewoods.ethernet import OPTICAL_ATTACHMENTS, latency_ns as ethernet_delay, peer_bundle_ports, rates

        ethernet = link.get("ethernet")
        intake = link.get("endpoint_bytes_per_s")
        raw = link["lanes"] * link["lane_rate_gbps"] * 1e9 / (8 * link["wires_per_bit"])
        _, mac, installed = rates(ethernet) if ethernet else (raw, raw, raw)
        base_energy = link["energy_pj_per_bit"]
        pitch = decl.get("interposer_pitch_um")
        # Local package coordinates locate the collective independently of a
        # frame name, which is used to match placements across serving pools.
        derive = pitch is not None or (
            name == "within" and medium["kind"] == "interposer_25d" and base_energy is not None)
        circuits = {}
        if link.get("shared_directions") and pitch is None and decl.get("price_energy", True):
            raise ValueError(f"hardware.system.{name}.interposer_pitch_um: give the pitch for shared conductor energy")
        if derive:
            from silicon.links import characterize_link

            def circuit(at_length):
                if at_length not in circuits:
                    circuits[at_length] = characterize_link(
                        link_name, placement.wire_technologies[decl["host"]], "interposer_25d",
                        length_mm=at_length, clock_ghz=decl["lane_gbps"], lanes=link["lanes"],
                        **({"bump_pitch_um": pitch} if pitch is not None else {}))
                model = circuits[at_length]
                if model.lane_rate_gbps + EPS < decl["lane_gbps"]:
                    raise ValueError(f"hardware.system.{name}.lane_gbps: {at_length:g} mm interposer trace supports "
                                     f"{model.lane_rate_gbps:g} Gb/s per lane at the declared pitch")
                return model

            model = circuit(length)
            directions = 1 if link.get("shared_directions") else 2
            shoreline = directions * link["lanes"] * model.lane_pitch_um / 1000
            for slot in ports:
                block = placement.blocks[decl["host"]][f"collective/{name}/{slot}"]
                span = block.rect.width if block.side in ("south", "north") else block.rect.height
                if span + EPS < shoreline:
                    raise ValueError(f"hardware.floorplan: collective/{name}/{slot} needs {shoreline:g} mm shoreline")
            link["source"] = model.source
            link["assumptions"]["energy_pj_per_bit"] = (
                "Derived from silicon.links at each placed trace length and the resolved interposer bump pitch.")
            network["interposer_pitch_um"] = model.derived_from["bump_pitch_um"]
            network["interposer_pitch_source"] = "declaration" if pitch is not None else "wiring technology"
        propagation = propagation_velocity(medium)
        attachment_delay = link["latency_ns"] - length / propagation

        def price(slots, external_length):
            ends = [ports[slot] for slot in slots]
            capacity = min(end.get("bandwidth_bytes_per_s", float("inf")) for end in ends)
            if ethernet and intake is not None:
                capacity = min(capacity, intake)
            endpoint_delay = sum(end["latency_ns"] for end in ends)
            endpoint_energy = sum(end["energy_pj_per_bit"] for end in ends)
            flight = external_length / propagation
            if ethernet and ethernet not in OPTICAL_ATTACHMENTS:
                ethernet_delay(ethernet, flight)
            external_delay = attachment_delay + flight
            effective = min(installed, capacity)
            wire_energy = (circuit(external_length).energy_pj_per_bit
                           if derive and base_energy is not None else base_energy)
            return dict(length_mm=external_length, external_latency_ns=external_delay,
                        external_propagation_ns=external_length / propagation,
                        external_attachment_latency_ns=attachment_delay,
                        latency_ns=external_delay + endpoint_delay, endpoint_latency_ns=endpoint_delay,
                        external_energy_pj_per_bit=wire_energy,
                        energy_pj_per_bit=None if wire_energy is None else wire_energy + endpoint_energy,
                        endpoint_energy_pj_per_bit=endpoint_energy,
                        endpoint_bytes_per_s=capacity if capacity < float("inf") else None,
                        effective_bytes_per_s=effective,
                        **({"ethernet": ethernet, "mac_bytes_per_s": mac,
                            "full_frame_payload_bytes_per_s": installed} if ethernet else {}),
                        binding="on-die endpoints" if effective < installed else "external attachment")

        package_rows = {(tuple(row["ranks"]), tuple(row["ports"])): row for row in placement.records
                        if row["family"] == "collective package" and row["link"] == link_name}
        edges = []
        ports_per_peer = 1
        if decl["topology"] == "switch":
            # Alpha-beta counts each rank-to-switch leg separately and stripes
            # across every declared port. It can use the common cost of equivalent legs.
            prices = [price((slot,), length) for slot in sorted(ports)]
        else:
            count = system["chips_per_package" if name == "within" else "packages"]
            # A two-package board ring can install a port in both directions.
            dual_ring = name == "between" and decl["topology"] == "ring" and count == 2 and len(ports) >= 2
            ports_per_peer = peer_bundle_ports(ethernet, decl["topology"], len(ports), count)
            pairs = port_pairs(decl["topology"], count, dual_ring=dual_ring, ports_per_peer=ports_per_peer)
            for a, ap, b, bp, axis in pairs:
                row = package_rows.get(((a, b), (ap, bp)))
                cost = price((ap, bp), row["length_mm"] if row else length)
                if row is not None:
                    row.update(energy_pj_per_bit=cost["external_energy_pj_per_bit"], latency_ns=cost["external_latency_ns"],
                               propagation_ns=cost["external_propagation_ns"],
                               attachment_latency_ns=attachment_delay,
                               bandwidth_bytes_per_s=installed, effective_bytes_per_s=installed,
                               binding="external attachment")
                shared = ({"shared_wire": shared_wire_id(link_name, a, ap, b, bp)}
                          if link.get("shared_directions") else {})
                for first, first_port, last, last_port, forward in ((a, ap, b, bp, True), (b, bp, a, ap, False)):
                    edges.append(dict(from_rank=first, from_port=first_port, to_rank=last, to_port=last_port,
                                      axis=axis, forward=forward, from_branches=branches[first_port],
                                      to_branches=branches[last_port], installed_bytes_per_s=raw, **cost, **shared))
            prices = edges
        if not prices:
            # A rank-local inventory can include spare ports even with no peers.
            prices = [price((slot,), length) for slot in sorted(ports)]
        first = prices[0]
        equivalent = all(row[key] == first[key] or (row[key] is not None and first[key] is not None
                                                     and isclose(row[key], first[key], rel_tol=EPS, abs_tol=EPS))
                         for row in prices for key in ("effective_bytes_per_s", "latency_ns", "energy_pj_per_bit",
                                                       "endpoint_energy_pj_per_bit"))
        limiting = min(prices, key=lambda row: row["effective_bytes_per_s"])
        effective = limiting["effective_bytes_per_s"]
        used_ports = defaultdict(set)
        for edge in edges:
            used_ports[edge["from_rank"]].add(edge["from_port"])
        active = max(map(len, used_ports.values()), default=len(ports))
        group = system["chips_per_package" if name == "within" else "packages"]
        rates = dict.fromkeys(range(group), 0.0)
        for edge in edges:
            rates[edge["from_rank"]] += edge["effective_bytes_per_s"]
        per_rank = (sum(row["effective_bytes_per_s"] for row in edges) / group if edges else
                    sum(row["effective_bytes_per_s"] for row in prices))
        local = system["chips_per_package"]
        chip_rates = ({package * local + offset: rate for package, rate in rates.items() for offset in range(local)}
                      if name == "between" else
                      {package * local + chip: rate for package in range(system["packages"]) for chip, rate in rates.items()})
        network.update(
            directed_edges=edges, equivalent_edges=equivalent, active_links_per_chip=active,
            **({"ports_per_peer": ports_per_peer} if ports_per_peer > 1 else {}),
            installed_group=group,
            port_branches=branches,
            hop_scope=("End-to-end directed hop including the external trace and both on-die port legs." if edges else
                       "Rank-to-switch leg or one unpaired external port, including its on-die port leg."),
            endpoint_energy_pj_per_bit=first["endpoint_energy_pj_per_bit"],
            endpoint_latency_ns=first["endpoint_latency_ns"],
            endpoint_idle_w_per_rank=sum(port["idle_w"] for port in ports.values()),
            delivery_bandwidth={"installed_external_bytes_per_s": raw,
                                **({"external_payload_bytes_per_s": installed,
                                    "external_mac_bytes_per_s": mac} if ethernet else {}),
                                "endpoint_bytes_per_s": limiting["endpoint_bytes_per_s"],
                                "effective_bytes_per_s": effective, "effective_bytes_per_s_per_rank": per_rank,
                                "binding": limiting["binding"],
                                **({"outgoing_effective_bytes_per_s_by_chip": chip_rates} if edges else {})})
        if not package_rows:
            placement.records.append({"family": "collective external", "host": decl["host"],
                                      "from": f"{name} external port", "to": f"{name} peer external port",
                                      "link": link_name, "length_mm": length,
                                      "length_source": placement.length_sources[f"system.{name}.{key}"],
                                      "energy_pj_per_bit": first["external_energy_pj_per_bit"],
                                      "latency_ns": link["latency_ns"],
                                      "propagation_ns": length / propagation, "attachment_latency_ns": attachment_delay,
                                      "bandwidth_bytes_per_s": installed, "effective_bytes_per_s": installed,
                                      "binding": "external attachment"})
        if derive:
            link["leakage_w_per_lane"] = max(model.leakage_w_per_lane for model in circuits.values())
        if ethernet:
            link["endpoint_bytes_per_s"] = limiting["endpoint_bytes_per_s"]
        else:
            link["lane_rate_gbps"] = effective * 8 * link["wires_per_bit"] / (link["lanes"] * 1e9)
        link.update(energy_pj_per_bit=first["energy_pj_per_bit"], latency_ns=first["latency_ns"])
        link.setdefault("assumptions", {})["placement"] = (
            "Equivalent placed hop including its attached die port legs." if equivalent else
            "Minimum active-edge bandwidth. Use directed edge timing and energy for routed traffic.")
