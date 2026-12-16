"""Bind validated placement to fabric links, ports and installed resources."""

from collections import defaultdict

from noblewoods.floorplan import EPS, FIELD
from noblewoods.floorplan_routes import (
    aggregate_branches, bus_defaults, bus_handoff_estimate, parallel_sources, wire_groups,
)


def budget(placement, die, resources):
    name = die["name"]
    expected = _port_keys(placement, name)
    edge_keys = expected["edge"]
    area_keys = expected["area"]
    grouped = {}
    for kind, keys, ports in (("edge", edge_keys, resources["edge_ports"]),
                              ("area", area_keys, resources["bond_windows"])):
        by_owner = defaultdict(list)
        for port in ports:
            by_owner[port["owner"]].append(port)
        used = {}
        for key, owner in keys.items():
            if not by_owner[owner]:
                raise ValueError(f"{FIELD}.dies.{name}.blocks.{key}: no installed {kind} port")
            used[key] = by_owner[owner].pop(0)
        if any(by_owner.values()):
            raise ValueError(f"{FIELD}.dies.{name}.blocks: installed {kind} ports are missing")
        grouped[kind] = used
    policy = placement.policy
    edges, available = placement.check_ports(
        name, grouped["edge"], grouped["area"], float(die.get("edge_fraction", policy["edge_fraction"])),
        float(die.get("bond_fraction", policy["maximum_bond_fraction"])))
    box = placement.outlines[name]
    fraction = float(die.get("edge_fraction", policy["edge_fraction"]))
    return edges, available, 2 * (box.width + box.height) * fraction


def _port_keys(placement, host):
    from noblewoods.fabric import _sku

    result = defaultdict(dict)
    for key, (kind, _) in placement.expect[host].items():
        if key.startswith("phy/"):
            owner = key.removeprefix("phy/").rsplit("/", 1)[0]
        elif key.startswith("collective/"):
            owner = placement.data["system"][key.split("/")[1]]["attachment"]
        elif key == "bond/carrier":
            owner = "carrier_bond"
        else:
            continue
        result[kind][key] = owner
    return result


def placed_delivery(placement, levels, topology, links, used, profile, timing):
    from noblewoods.process_nodes import process_node

    tier_routes = wire_groups(placement, levels, topology, profile, timing)
    process = process_node(profile["node"], f"hardware.dies.{placement.compute}.node")
    placement.default_assumptions = bus_defaults(placement, process)
    groups = defaultdict(lambda: defaultdict(list))
    for row in placement.records:
        if row["family"] in {"controller", "SRAM gap"}:
            groups[row["link"]][row.get("bank_slot")].append(row)
    delivery = {}
    branches = {}
    per_bank_intake = max(profile["ingress"]["peak_bytes_per_s"].values()) / placement.banks
    for name, slots in groups.items():
        rows = [parallel_sources(slots[slot]) for slot in sorted(slots, key=lambda slot: slot or int())]
        host = rows[0]["host"]
        compiled = aggregate_branches(rows, timing)
        if compiled:
            if handoff := bus_handoff_estimate(rows):
                compiled["link_circuits"] = {"timing_estimates": {"bus_handoff_control": handoff}}
            links[name] = compiled
            branches[name] = rows
        if rows[0]["family"] == "controller":
            rates = [row.get("bandwidth_bytes_per_s", float("inf")) for row in rows]
            demand = sum(max(r.get("requested_bytes_per_s", r["effective_bytes_per_s"]) / r["source_share"]
                             for r in sources) for sources in slots.values())
            routed_capacity = min(rates) * len(rows)
            capacity = min(routed_capacity, demand)
            sources = {wire["from"]: wire["source_supply_bytes_per_s"] for wires in slots.values() for wire in wires
                       if "source_supply_bytes_per_s" in wire}
            delivery[name] = {
                "link": name if compiled else None, "host": host, "branches": rows,
                "source_supply_bytes_per_s": sources, "intake_per_bank_bytes_per_s": per_bank_intake,
                "capacity_bytes_per_s": capacity,
                "installed_bytes_per_s": sum(row.get("installed_bytes_per_s", row.get("bandwidth_bytes_per_s", float()))
                                             for row in rows),
                "requested_bytes_per_s": demand, "routing_capacity_bytes_per_s": routed_capacity if compiled else None,
                "binding": ("track allocation" if routed_capacity < demand else
                            "memory attachment supply" if sources and sum(sources.values()) <= demand else
                            "logic intake"),
                "lane_count": sum(row["lane_count"] for row in rows),
                "route_length_mm": max(row["length_mm"] for row in rows),
                **{key: sum(row[key] for row in rows) for key in ("area_mm2", "track_area_mm2", "idle_w")},
                "track_budget_mm2": placement.outlines[host].area * placement.bus["track_share"]
                * len(placement.bus["layers"]),
                "clock_ghz": placement.bus["clock_ghz"],
                "source": "FreePDK45 characterized placement distances",
                "assumptions": {"placement": "Actual panel traffic uses the corresponding bank slot.",
                                "capacity": "Balanced delivery ceiling for data traffic alone. "
                                            "Command bytes also occupy the installed conductors."},
            }
    for level in levels:
        name = level["name"]
        gap = f"{name}_sram_gap"
        if gap in links:
            level["link"] = gap
            level["request_path"] = [gap]
            detail = topology[name]
            detail["sram_gap"] = gap
            raw_rate = links[gap]["lanes"] * links[gap]["lane_rate_gbps"] * 1e9 / (8 * links[gap]["wires_per_bit"])
            granule = level["access_granularity_bytes"]
            request_bytes = (level.get("controller_pipeline") or {}).get("request_bytes")
            read_traffic = 1 + request_bytes / granule if request_bytes else None
            detail["sram_gap_port_bytes_per_s"] = raw_rate
            detail["sram_gap_bytes_per_read_byte"] = read_traffic
            detail["controller_path_bytes_per_s"] = raw_rate / read_traffic if read_traffic else None
    for host, resources in used.items():
        resources["controller_route_mm2"] += placement.cell_area[host]
    return delivery, tier_routes, branches


def finish_records(placement, links, topology=None):
    for row in placement.records:
        if "energy_pj_per_bit" in row:
            continue
        link = links[row["link"]]
        row.update(energy_pj_per_bit=link["energy_pj_per_bit"], latency_ns=link["latency_ns"])
        if "lanes" in link:
            rate = link["lanes"] * link["lane_rate_gbps"] * 1e9 / (8 * link["wires_per_bit"])
            if row["family"] == "memory attachment":
                rate /= topology[row["tier"]]["instances"]
            row.update(bandwidth_bytes_per_s=rate, effective_bytes_per_s=rate, binding="attachment lanes")
        if row["family"] == "memory attachment" and topology:
            record = topology[row["tier"]]
            # A directional DQ price replaces the attachment's per-bit coefficient; name where it is charged.
            if row["energy_pj_per_bit"] is None and (record.get("dram_energy") or {}).get("dq_energy"):
                row["energy_scope"] = f"memory.{row['tier']}.dq_energy"
            organization = record.get("dram_timing", {}).get("organization", {})
            if per_instance := organization.get("pseudochannels_per_instance"):
                first = row["instance"] * per_instance
                row["pseudochannel_slots"] = [first, first + per_instance]


def route_families(fabric):
    """Sum installed conductors and report traffic-effective rates at each family boundary."""
    families = defaultdict(list)
    for row in fabric["floorplan"]["routes"]:
        families[row["family"]].append(row)
    result = {}
    for family, routes in families.items():
        count = len(routes)
        lengths = [r["length_mm"] for r in routes]
        installed = sum(r.get("bandwidth_bytes_per_s", float()) for r in routes)
        effective = sum(r.get("effective_bytes_per_s", float()) for r in routes)
        bindings = {r["binding"] for r in routes}
        if family == "controller":
            controller = fabric["controller_routes"].values()
            effective = sum(row["capacity_bytes_per_s"] for row in controller)
            if any(row["binding"] != "track allocation" for row in controller):
                bindings.discard("requested rate")
                bindings.update(row["binding"] for row in controller if row["binding"] != "track allocation")
        elif family == "SRAM gap":
            tier_rates = [tier["controller_path_bytes_per_s"] for tier in fabric["memory"].values()
                          if tier.get("sram_gap")]
            effective = None if None in tier_rates else sum(tier_rates)
            bindings.add("SRAM request width unresolved" if effective is None else "SRAM read commands")
        elif family == "collective endpoint":
            ports = defaultdict(list)
            for row in routes:
                ports[row["from"]].append(row)
            effective = sum(parallel_sources(rows)["effective_bytes_per_s"] for rows in ports.values())
        elif family == "serving endpoint":
            serving = defaultdict(list)
            for row in routes:
                serving[row["link"]].append(row)
            effective = sum(parallel_sources(rows)["effective_bytes_per_s"] for rows in serving.values())
        constrained = bindings - {"requested rate", "coincident pins"}
        prices = [r["energy_pj_per_bit"] for r in routes]
        scopes = sorted({r["energy_scope"] for r in routes if "energy_scope" in r})
        result[family] = {
            "count": count, "length_mm": (min(lengths), sum(lengths) / count, max(lengths)),
            "energy_pj_per_bit": None if None in prices else sum(prices) / count,
            "latency_ns": sum(r["latency_ns"] for r in routes) / count,
            "installed_bytes_per_s": installed, "effective_bytes_per_s": effective,
            "binding": sorted(constrained or bindings),
            **({"energy_scope": scopes} if scopes else {}),
        }
    return result
