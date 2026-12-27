"""Compile technology, attachment and package descriptions to the evaluation API."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
import math
from pathlib import Path
from typing import get_args

from vlsr.clock_domains import clock_mode, configure_profile_clocks, routing_clock
from vlsr.evaluate import BITS_PER_BYTE, HZ_PER_GHZ, NS, PJ

from vlsr.backends.hotspot import _ZERO_C_K
from vlsr.default_assumptions import default_scope, use_default
from vlsr.accuracy import choice as accuracy_choice
from vlsr.circuit_parts import active as circuit_parts
from vlsr.design_attachments import record_clock_boundary
from vlsr.dram_energy import (clocked_hbm_characterization, clocked_hbm_dq_energy, close_dq_gap, dq_energy,
                                    dq_transition_characterization,
                                    install_array_energy)
from vlsr.dram_timing import derive_dram_timing, dram_bandwidth, qualify_device_record
from vlsr.ethernet import KR4, KR4_UNSPECIFIED, optical_link, validate_electrical_process
from vlsr.expert_network_inputs import exchange_inputs
from vlsr.expert_study import study_memory
from vlsr.ir import TensorClass
from vlsr.link_endpoint import (LIGHT_MM_PER_NS, characterization, hbm_geometry, hbm_phy_area,
                                      hbm_placement_minimum_mm, lumped_endpoint, parallel_circuits,
                                      parallel_payload_capacity, parallel_signals, propagation_velocity, routed_lane,
                                      )
from vlsr.memory_organization import population_fields
from vlsr.fabric_path_timing import (
    LOCAL_HANDOFF_STAGES, apply_phy_timing, charge_local_link_estimates, controller_pipeline, controller_power,
    device_phase_timing, hbm3_read_pin_fields, router_pipeline, timed_controller_pipeline,
    timing_profiles,
)
from vlsr.link_characterization import (
    READY_CLIENT_BRIDGE, apply_endpoint_characterization, apply_kr4_link_default, apply_lane_standby_default,
    hbm_device_dq_estimate,
)
from vlsr.presets import HW_DIR
from vlsr.presets import tile_derivations as td
from vlsr.process_nodes import on_die_node, process_node, registered_wire_process
from vlsr.spec import _hardware_from_rates, load_yaml, parse_bandwidth, parse_bytes


FORMAT = "vlsr.fabric/1"
SIGNALS_PER_DUPLEX_LANE = 4

_SYSTEM_FIELDS = ["within", "between", "wafer_stitch", "source", "assumptions", "network_levels", "collective_policy",
                  "network_attachments", "network_endpoint", "rank_order", "network_trace"]


@lru_cache
def catalog():
    data = load_yaml(HW_DIR.parent / "fabric" / "catalog.yaml")
    for medium in data["attachments"].values():
        if "propagation" in medium:
            medium["propagation_mm_per_ns"] = LIGHT_MM_PER_NS / medium["propagation"]["effective_index"]
    return data


def layout_default(field, unit, *, bounds=None):
    layout = catalog()["layout"]
    basis = layout["assumptions"].get(field, layout["source"])
    return use_default(f"fabric.layout.{field}", layout[field], unit, basis,
                       relative_sensitivity=True, bounds=bounds)


def wafer_budget_mm2(die):
    from vlsr.cost import default_cost_catalog

    node = process_node(die["node"], f"hardware.dies.{die['name']}.node")
    scenario = node.require("cost_scenario_nm", "hardware.system.wafer_stitch")
    radius = default_cost_catalog().wafers[scenario].usable_diameter_mm / 2
    return math.pi * radius**2


def interposer_budget():
    medium = catalog()["attachments"]["hbm_interposer"]
    return use_default("attachments.hbm_interposer.outline_budget_mm2", medium["outline_budget_mm2"], "mm²",
                       medium["source"], relative_sensitivity=True, conditional=True)


def _catalog_default(key, record, field, unit, *, bounds=None, sensitivity=None):
    basis = record.get("assumptions", {}).get(field, record["source"])
    return use_default(f"{key}.{field}", record[field], unit, basis, sensitivity=sensitivity,
                       relative_sensitivity=sensitivity is None, bounds=bounds, conditional=True)


def attachment_default(medium, field, unit, *, bounds=None, sensitivity=None):
    if medium.get("declared"):
        return medium[field]
    return _catalog_default(medium["catalog_key"], medium, field, unit, bounds=bounds, sensitivity=sensitivity)


def attachment_length(medium, declaration, label, *, field="length_mm"):
    if isinstance(medium.get("ethernet"), dict):
        reach = medium["reach_mm"]
    else:
        reach = attachment_default(medium, "reach_mm", "mm") if "reach_mm" in medium else None
    if field in declaration:
        length = declaration[field]
        if type(length) not in (int, float) or not math.isfinite(length):
            raise ValueError(f"{label}.{field} must be a finite length in mm")
        return length, reach
    if "reference_route_mm" not in medium:
        return reach, reach
    nominal = medium["reference_route_mm"]
    if isinstance(medium.get("ethernet"), dict):
        return nominal, reach
    sensitivity = (nominal, reach) if not nominal and reach is not None else None
    length = attachment_default(medium, "reference_route_mm", "mm", sensitivity=sensitivity)
    return length, reach


def _bond_geometry(medium):
    parent = medium.get("pad_geometry")
    if parent:
        medium = _sku(parent, "attachments")
    pitch = attachment_default(medium, "pitch_um", "µm") / 1000
    fraction = attachment_default(medium, "data_fraction", "fraction", bounds=(0, 1))
    return pitch, fraction


def _keys(item, required, optional=()):
    if not isinstance(item, Mapping):
        raise ValueError(f"expected a mapping with physical fields {', '.join(required) or ', '.join(optional)}")
    missing = set(required) - set(item)
    unknown = set(item) - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"fabric fields missing {sorted(missing)}, unknown {sorted(unknown, key=repr)} in {item!r}")


def _proxy_inputs(records):
    if not isinstance(records, Mapping):
        raise ValueError("proxy_inputs must map physical input names to source and scope records")
    for name, record in records.items():
        _keys(record, ["source", "scope"])
        if not isinstance(name, str) or not name.strip() or any(
                not isinstance(value, str) or not value.strip() for value in record.values()):
            raise ValueError("proxy_inputs names, sources and scopes must be nonempty strings")
    return dict(records)


def _positive(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be positive")
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be a positive finite number") from None
    if not math.isfinite(n) or n <= 0:
        raise ValueError(f"{label} must be positive")
    return n


MAX_COUNT = 10**9  # numerical: beyond any physical inventory, and still exact in every float expression
MAX_SRAM_EXCESS = 10  # numerical: SRAM macros over this many die areas are not laid out
MAX_PORTS = 100_000  # numerical: each installed port is laid out on its own


def _count(n, label):
    if type(n) is not int or n < 1:
        raise ValueError(f"{label} must be a positive integer")
    if n > MAX_COUNT:
        raise ValueError(f"{label}: at most {MAX_COUNT:,} can be modelled")
    return n


def _named(items, label):
    if not isinstance(items, list):
        raise ValueError(f"{label} records must be a list of named mappings")
    out = {}
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"each {label} record must be a named mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name or name in out:
            raise ValueError(f"missing or duplicate {label} name {name!r}")
        out[name] = item
    return out


def _sku(name, section):
    if section == "attachments":
        from vlsr.design_attachments import active

        declared = active()
        if declared and name in declared:
            return declared[name]
    try:
        if section == "memory" and (replacement := catalog().get("retired_memory", {}).get(name)):
            raise ValueError(f"memory {name!r} described a specific product's stack and is retired; select "
                             f"{replacement!r}, whose device population follows the selected standard mode")
        record = catalog()[section].get(name)
        if record is None:
            record = study_memory(name) if section == "memory" else None
        if record is None:
            raise KeyError(name)
        if "organization" in record:
            population = record["organization"]
            if population["source"].startswith("Design:"):
                population = dict(population)
                for field, unit in (("component_density_gib", "Gib"), ("components_per_instance", "devices"),
                                    ("channels_per_instance", "channels"), ("dq_bits_per_channel", "bits"),
                                    ("pin_rate_gbps", "Gb/s/pin")):
                    stable = field in {"component_density_gib", "pin_rate_gbps"}
                    population[field] = use_default(
                        f"memory.{name}.organization.{field}", population[field], unit, population["source"],
                        relative_sensitivity=stable, conditional=True,
                        limitation=None if stable else "Changing bank, die or lane topology requires a separate physical plan.")
            fields = population_fields(population, bits_per_byte=BITS_PER_BYTE, hz_per_ghz=HZ_PER_GHZ)
            record = {**record, **fields, "organization": population, "catalog_name": name}
        if section == "attachments":
            record = {**record, "catalog_key": f"attachments.{name}"}
        geometry = record.get("pad_geometry")
        if geometry:
            pads = _pdn_data_fraction(geometry, catalog()["attachments"][geometry])
            record = {**record, "pitch_um": pads["pitch_um"], "data_fraction": pads["data_fraction"],
                      **({"data_fraction_source": pads["data_fraction_source"]} if "data_fraction_source" in pads else {})}
            if "derive" in record:
                record["derive"] = {**record["derive"], "pitch_um": pads["pitch_um"]}
            return record
        return _pdn_data_fraction(name, record) if section == "attachments" else record
    except KeyError:
        raise ValueError(f"unknown {section} {name!r}; available: {', '.join(catalog()[section])}") from None


def _pdn_data_fraction(name, record):
    """Opt-in: ``data_fraction: pdn`` takes the payload share of pad sites left after the static power/ground pads
    the derivation (vlsr.derivations.pdn, data/derivations/pdn.json) places for the reference compute tile at
    this attachment's pitch. Labelled an upper bound: clock, repair and dynamic-droop pads are not deducted."""
    if record.get("data_fraction") != "pdn":
        return record
    from vlsr.spec import load_yaml
    from vlsr._resources import resource_path

    from vlsr.techpack import data_file

    derived = load_yaml(data_file("derivations.pdn"))["bandwidth_density"].get(name)
    if derived is None or derived["pitch_um"] != record.get("pitch_um"):
        raise ValueError(f"attachment {name}: data_fraction: pdn needs the PDN derivation at its pitch; run "
                         f"python -m vlsr.derivations.pdn")
    return {**record, "data_fraction": derived["pdn_data_fraction_max"],
            "data_fraction_source": f"vlsr.derivations.pdn: {derived['label']}"}


def _carrier_medium(decl, medium):
    """Design opt-ins on the bonded carrier interface. ``esd`` puts the silicon.links ESD cell on every pad of a
    circuit-derived attachment (docs/ESD.md). ``data_fraction: pdn`` takes the payload pad share left after the static
    power/ground pads at the attachment's pad geometry (docs/POWER_DELIVERY.md). Without them the catalog interface
    is unchanged."""
    if "esd" in decl:
        if "derive" not in medium:
            raise ValueError(f"hardware.carrier_link.esd: {decl['attachment']} uses a catalog endpoint envelope; "
                             "ESD capacitance needs an attachment with a circuit derivation")
        if not isinstance(decl["esd"], Mapping):
            raise ValueError("hardware.carrier_link.esd: give a mapping such as {model: cdm, target_v: 5}")
        medium = {**medium, "derive": {**medium["derive"], "esd": dict(decl["esd"])}}
    if "data_fraction" in decl:
        if decl["data_fraction"] != "pdn":
            raise ValueError("hardware.carrier_link.data_fraction: use pdn, or omit it to keep the attachment's "
                             "declared payload share")
        geometry = medium.get("pad_geometry", decl["attachment"])
        pads = _pdn_data_fraction(geometry, {**catalog()["attachments"][geometry], "data_fraction": "pdn"})
        medium = {**medium, "data_fraction": pads["data_fraction"], "data_fraction_source": pads["data_fraction_source"]}
    return medium


def _port_rate(lanes, lane_rate):
    return lanes * lane_rate * HZ_PER_GHZ / BITS_PER_BYTE


def _port_count(bandwidth, lane_rate):
    return math.ceil(bandwidth / _port_rate(1, lane_rate) - math.ulp(bandwidth / _port_rate(1, lane_rate)))


def _link(medium, bandwidth, length, physical_lanes=None, *, ports=1, nodes=(td.SILICON_TECH,), technology=None,
          path=None):
    """A sized parallel port plus PHY and propagation costs at the stated route length."""
    if isinstance(medium.get("ethernet"), dict):
        return optical_link(medium, bandwidth, length, physical_lanes, path)
    if medium.get("ethernet"):
        from vlsr.ethernet import link_model

        return link_model(medium, bandwidth, physical_lanes, length, propagation_velocity(medium), path)
    if "derive" in medium:
        from vlsr.package_wires import characterize_design_link
        from silicon.links import characterize_link

        if technology is None:
            raise ValueError("link attachment: circuit derivation requires a characterized endpoint technology")
        lanes = physical_lanes or _port_count(bandwidth, medium["gbps_per_lane"])
        params = {key: value for key, value in medium["derive"].items() if key not in {"source", "assumptions"}}
        lateral = medium["derive"]["kind"] == "interposer_25d"
        if lateral:
            # The derived interposer channel is the route itself: its RDL delay replaces flight time.
            params["length_mm"] = length
        characterize = characterize_link if medium.get("declared") else characterize_design_link
        derived = asdict(characterize("fabric_port", technology, lanes=lanes, source=medium["source"], **params))
        derived.pop("name")
        needed = bandwidth * BITS_PER_BYTE / (lanes * HZ_PER_GHZ)
        payload_rate = derived["lane_rate_gbps"] / derived["wires_per_bit"]
        if medium.get("declared") and needed > payload_rate + math.ulp(payload_rate):
            raise ValueError(f"attachment needs {needed:g} Gb/s on each of {lanes} physical lanes; the derived "
                             f"{medium['derive']['kind']} lane closes at {payload_rate:g} Gb/s"
                             + (f" over {length:g} mm" if lateral else ""))
        if medium.get("declared"):
            ceiling = medium["gbps_per_lane"]
            if needed > ceiling + math.ulp(ceiling):
                raise ValueError(f"attachment needs {needed:g} Gb/s on each of {lanes} physical lanes; "
                                 f"the declared port provides {ceiling:g} Gb/s per physical lane")
            derived["lane_rate_gbps"] = min(needed, ceiling, payload_rate) * derived["wires_per_bit"]
            for key in ("request_latency_ns", "write_latency_ns"):
                if derived.get(key) is None:
                    derived.pop(key, None)  # Unset directions follow the derived read latency.
        if lateral:
            derived["assumptions"]["latency_ns"] = ("Driver, interposer RDL and microbump delay from silicon.links "
                                                      "over the declared route length.")
        else:
            derived["latency_ns"] += length / propagation_velocity(medium)
            derived["assumptions"]["latency_ns"] = ("Vertical interface delay from silicon.links plus propagation in "
                                                      "the separately declared endpoint extension.")
        return derived
    lanes = physical_lanes or ports * _port_count(bandwidth / ports, medium["gbps_per_lane"])
    lane_rate = bandwidth * BITS_PER_BYTE / (lanes * HZ_PER_GHZ)
    if lane_rate > medium["gbps_per_lane"] + math.ulp(medium["gbps_per_lane"]):
        raise ValueError(f"attachment needs {lane_rate:g} Gb/s on each of {lanes} physical lanes, "
                         f"only {medium['gbps_per_lane']:g} Gb/s per lane available")
    published = medium.get("published_link")
    budget = medium.get("endpoint_budget") or published
    routing = medium.get("route_circuit")
    lumped = "lumped_endpoint" in medium
    if (not routing and lumped and budget and lane_rate <= 1 / characterization()["period_ns"]
            and length <= medium["reference_route_mm"]):
        budget = None
    characterized = {}
    if budget:
        key = medium["catalog_key"] + (".published_link" if published else ".endpoint_budget")

        def endpoint(field, unit):
            nominal = budget[field]
            return use_default(f"{key}.{field}", nominal, unit, budget["source"],
                               sensitivity=(nominal / 2, 2 * nominal), conditional=True)

        latency = endpoint("latency_ns", "ns")
        energy = endpoint("energy", "pJ/payload bit") if "energy" in budget else medium.get("energy")
    elif routing:
        latency = energy = float()
    elif lumped:
        characterized = lumped_endpoint(medium, lane_rate)
        latency = characterized.pop("latency_ns")
        energy = characterized.pop("energy_pj_per_bit")
    else:
        latency = medium["latency_ns"]
        energy = medium["energy"]
    if published:
        idle = published["idle"]
        share = use_default(f"{key}.idle.power_share", idle["power_share"], "fraction", idle["source"],
                            sensitivity=(idle["power_share"] / 2, 2 * idle["power_share"]), bounds=(0, 1), conditional=True)
        characterized["leakage_w_per_lane"] = share * energy * lane_rate * PJ * HZ_PER_GHZ
    if routing:
        technology = technology or td.SILICON_TECH
        pitch = routing["bump_pitch_um"]
        microbump = None
        if routing.get("design_microbump") and not registered_wire_process(technology):
            from vlsr.package_wires import design_microbump

            microbump = design_microbump(technology, pitch)
        model, detail = routed_lane(technology, medium["kind"], length, lane_rate, pitch, td.DATA_ACTIVITY,
                                    microbump=microbump)
        energy = model.energy_pj_per_bit
        latency += model.latency_ns
        characterized.update(lane_pitch_um=model.lane_pitch_um,
                             route_circuit={"source": f"{routing['source']} {model.source}",
                                            "cell_area_um2_per_lane": detail.cell_area_um2,
                                            "c_ground_ff": detail.c_ground_ff, "c_coupling_ff": detail.c_coupling_ff,
                                            "modeled_rate_gbps": model.lane_rate_gbps,
                                            "installed_lane_gbps": lane_rate,
                                            "bump_pitch_um": routing["bump_pitch_um"]})
        channel = getattr(detail, "passive_channel", None)
        if channel is not None:
            from silicon.links import elmore_ps

            characterized["route_circuit"]["passive_rc"] = {
                "length_mm": length,
                "resistance_ohm": channel.r_total_ohm,
                "unloaded_elmore_ps": {
                    name: elmore_ps(0, replace(channel, miller=miller), 0)
                    for name, miller in (("same_direction", 0), ("quiet", 1), ("opposite_direction", 2))
                },
            }
        for field in ("fixed_pj_per_bit", "switching_pj_per_toggle", "leakage_w_per_lane",
                      "coupling_pj_per_toggle", "miller", "coupling_topology", "wires_per_bit"):
            if getattr(model, field) is not None:
                characterized[field] = getattr(model, field)
        if model.lane_rate_gbps + math.ulp(lane_rate) < lane_rate:
            characterized["timing_unknown"] = ("analytical_lane_rate_below_declared_dq_rate",)
    circuits = parallel_circuits(medium, lanes, td.DATA_ACTIVITY, ports=ports)
    if circuits:
        if lumped and budget:
            circuits["lane_rate_status"] = "independent endpoint budget outside the characterized rate or reference route"
            characterized["timing_unknown"] = ("phy_and_protocol_endpoint", "parallel_lane_and_channel")
        increment = sum(circuits["energy_increment_pj_per_payload_bit"].values())
        energy += increment
        if "fixed_pj_per_bit" in characterized:
            characterized["fixed_pj_per_bit"] += increment
        latency += sum(circuits["latency_increment_ns"].values())
        characterized.setdefault("link_circuits", {}).update(circuits)
    if routing:
        characterized.setdefault("link_circuits", {})["routed_lane"] = characterized.pop("route_circuit")
    ns = latency + length / propagation_velocity(medium)
    scope = budget["source"] if budget else characterized.pop("scope", None)
    return {
        "kind": medium["kind"], "activity": td.DATA_ACTIVITY, "energy_pj_per_bit": energy,
        "lanes": lanes, "lane_rate_gbps": lane_rate,
        "wires_per_bit": catalog()["layout"]["parallel_wires_per_bit"],
        "latency_ns": ns, "read_host_share": medium.get("host_read_share"),
        "source": medium["source"],
        # A published link's latency is measured from one die's link interface to the other's, so no endpoint stage is open.
        **({"timing_unknown": ("phy_and_protocol_endpoint",)} if budget and not published else {}),
        **characterized,
        "assumptions": {
            "latency_ns": (scope or
                           "Fixed endpoint latency plus route propagation at the catalog velocity. Interface scheduling and queuing are separate."),
            "energy_pj_per_bit": ((routing and characterized["link_circuits"]["routed_lane"]["source"]) or scope or
                                  "Fixed endpoint or connection proxy at its cited operating point; route-length-dependent energy is modeled on the 45 nm controller wires."),
            "leakage_w_per_lane": (published["idle"]["source"] if published else
                                   "Circuit-model leakage per active or idle installed wire."
                                   if "leakage_w_per_lane" in characterized else
                                   "The selected external source does not isolate endpoint idle. No independent PHY idle is charged."),
        },
    }


def attachment_shoreline_mm(medium, bandwidth, lanes):
    """Size the installed edge contacts independently from payload rate where their layout is declared."""
    if medium.get("declared"):
        return lanes * medium["gbps_per_lane"] / medium["gbps_per_mm"]
    if budget := medium.get("edge_signals"):
        key = medium["catalog_key"] + ".edge_signals"
        pitch = use_default(f"{key}.signal_pitch_um", budget["signal_pitch_um"], "µm/site", budget["source"],
                            relative_sensitivity=True, conditional=True)
        support = use_default(f"{key}.power_return_sites_per_lane", budget["power_return_sites_per_lane"],
                              "sites/lane", budget["source"], relative_sensitivity=True, conditional=True)
        return lanes * (SIGNALS_PER_DUPLEX_LANE + math.ceil(support)) * pitch / 1000
    density = attachment_default(medium, "gbps_per_mm", "Gb/s/mm")
    signals = parallel_signals(medium, lanes)
    if "modules" in signals:
        return signals["signal_lanes"] * medium["gbps_per_lane"] / density
    gbps = bandwidth * BITS_PER_BYTE / HZ_PER_GHZ
    return gbps / density


def _layable(count, owner):
    """Refuse an inventory too large to lay out before listing it."""
    if count > MAX_PORTS:
        raise ValueError(f"{owner}: {count:,} installed ports; a die edge or bond field lays out at most {MAX_PORTS:,}")


def _reserve_edge_ports(used, host, edge, count, owner, *, outside_area=None, outside_outline_mm=None):
    """Record one contiguous reservation per installed port."""
    _layable(count, owner)
    used[host]["edge_ports"].extend({"owner": owner, "mm": edge, "outside_area_mm2": outside_area or float(),
                                     **({"outside_outline_mm": list(outside_outline_mm)} if outside_outline_mm else {})}
                                   for _ in range(count))
    return {"edge_mm_per_host": edge * count}


def _port_geometry(used, medium, host, bandwidth, count, owner, *, lanes=None, edge_floor=None, overlap=None,
                   outside_area=None, outside_outline_mm=None):
    """Assign each endpoint a continuous edge segment or a dedicated overlap window."""
    if medium["geometry"] == "edge":
        payload = lanes or _port_count(bandwidth, medium["gbps_per_lane"])
        edge = max(edge_floor or float(), attachment_shoreline_mm(medium, bandwidth, payload))
        return _reserve_edge_ports(used, host, edge, count, owner, outside_area=outside_area,
                                   outside_outline_mm=outside_outline_mm)
    if medium["geometry"] == "area":
        pitch_mm, fraction = _bond_geometry(medium)
        payload = lanes or _port_count(bandwidth, medium["gbps_per_lane"])
        bond_area = parallel_signals(medium, payload)["signal_lanes"] * pitch_mm**2 / fraction
        stack_area = max(overlap or float(), bond_area)
        _layable(count, owner)
        used[host]["bond_windows"].extend({"owner": owner, "area_mm2": stack_area, "pad_area_mm2": bond_area}
                                         for _ in range(count))
        return {"bond_area_mm2_per_host": stack_area * count, "pad_area_mm2_per_stack": bond_area}
    return {}


def _layout_edges(name, width, fraction, ports, clearance, height=None, stack=None):
    """Pack each endpoint on one die side, square unless ``height`` is given. Outside devices occupy a second rail. ``stack``: width of a memory stack
    where the bus is counted from the stacks (accuracy.bus_edge): as many stand on a side as fit by it, and the side across is taken second."""
    sides = {side: [] for side in (("north", "south", "east", "west") if stack else ("north", "east", "south", "west"))}
    length = {side: width if height is None or side in ("north", "south") else height for side in sides}
    available = width * fraction
    for port in sorted(ports, key=lambda p: -max(p["mm"], math.sqrt(p["outside_area_mm2"]))):
        outline = math.sqrt(port["outside_area_mm2"])
        rail = outline + clearance if outline else float()
        chosen = next((side for at, side in sides.items()
                       if sum(p["mm"] for p in side) + port["mm"] <= length[at] * fraction
                       and ((len(side) + 1) * (stack + clearance) <= length[at] + clearance + 1e-9 if stack and outline else
                            sum(p["rail_mm"] for p in side) + rail <= length[at])), None)
        if chosen is None:
            required = sum(p["mm"] for p in ports)
            raise ValueError(f"{name}: {port['owner']} occupies {port['mm']:.2f} mm contiguous edge and "
                             f"{rail:.2f} mm interposer rail, with only {available:.2f} mm edge and {width:.2f} mm rail "
                             f"per side; total demand {required:.2f} mm across the four sides")
        chosen.append({**port, "rail_mm": rail})
    return sides


def _node_scale_profile(profile):
    """Under a predictive process node (vlsr.node_scaling.use), scale the characterized 45 nm logic profile:
    energies by the node's logic-energy factor, leakage by its leakage factor, areas by its logic-area factor.
    Clocks and rates are unchanged (iso-clock)."""
    from vlsr import node_scaling

    scaling = node_scaling.active()
    if scaling is None:
        return
    if scaling.unit_factors:
        # Anchored 7 nm: each compute unit (and its detail block) by its own routed ASAP7 block ratios.
        area_45 = sum(u.get("area_mm2") or 0.0 for u in profile["compute"])
        detail = {"mxu": "matrix", "vpu": "vector"}
        for unit in profile["compute"]:
            node_scaling.scale_logic(unit, scaling.unit(unit["name"]))
            if detail.get(unit["name"]) in profile:
                node_scaling.scale_logic(profile[detail[unit["name"]]], scaling.unit(unit["name"]))
        for name, w in (profile.get("powered_idle_w") or {}).items():
            profile["powered_idle_w"][name] = w * scaling.unit(name).f("logic_idle")
        rest = {k: v for k, v in profile.items() if k not in ("compute", "matrix", "vector", "powered_idle_w",
                                                              "logic_area_estimate_mm2", "compute_area_per_array_mm2")}
        node_scaling.scale_logic(rest, scaling)
        area_node = sum(u.get("area_mm2") or 0.0 for u in profile["compute"])
        ratio = area_node / area_45 if area_45 else scaling.f("logic_area")
        for k in ("logic_area_estimate_mm2", "compute_area_per_array_mm2"):
            if isinstance(profile.get(k), (int, float)):
                profile[k] *= ratio
        profile["node_scaling"] = scaling.summary()
        profile.setdefault("sources", []).append(
            f"Logic at {scaling.node} nm (PREDICTIVE, anchored on routed ASAP7 blocks): arrays x"
            f"{scaling.unit('mxu').f('logic_energy'):.3g} energy / x{scaling.unit('mxu').f('logic_area'):.3g} area, "
            f"vector lanes x{scaling.unit('vpu').f('logic_energy'):.3g} / x{scaling.unit('vpu').f('logic_area'):.3g} "
            "(vlsr.node_scaling.anchored; per-value sources in node_scaling.value_sources).")
        return
    node_scaling.scale_logic(profile, scaling)
    profile["node_scaling"] = scaling.summary()
    profile.setdefault("sources", []).append(
        f"Logic scaled from the characterized 45 nm profile to {scaling.node} nm (PREDICTIVE): energy "
        f"x{scaling.f('logic_energy'):.3g}, area x{scaling.f('logic_area'):.3g}, leakage x{scaling.f('leakage'):.3g} "
        "(vlsr.node_scaling, data/process_nodes/node_table.yaml).")


def _node_die_area(die, resources, profile, edge_fraction, clearance):
    """Under a predictive process node (vlsr.node_scaling.use), shrink the declared 45 nm die outline with its
    contents: area_node = area_45 x used_node / used_45, where used_45 is rebuilt from the scaled parts (logic and
    on-die SRAM divided by their area factors, controllers and route repeaters as logic; PHY landing and additional
    PHY are not scaled). The
    outline never falls below what the edge ports need: width >= each port's edge length / edge_fraction, its
    outside-device rail, and the span of the lateral devices along one edge (the HBM shoreline). Records the
    derivation on the die."""
    from vlsr import node_scaling

    scaling = node_scaling.active()
    if scaling is None:
        return
    fixed = resources["phy_landing_mm2"] + resources["additional_phy_mm2"]
    # Controller slices and route repeaters are scaled as logic (fabric_path_timing, the controller route).
    logic = (profile["logic_area_estimate_mm2"] + resources.get("controller_core_mm2", 0.0)
             + resources["controller_route_mm2"])
    sram = resources["on_die_mm2"]
    used_node = logic + sram + fixed
    used_45 = logic / scaling.f("logic_area") + sram / scaling.f("sram_area") + fixed
    area_45 = float(die["area_mm2"])
    content = area_45 * used_node / used_45
    width = 0.0
    for port in resources["edge_ports"]:
        outline = math.sqrt(port["outside_area_mm2"])
        width = max(width, port["mm"] / edge_fraction, outline + clearance if outline else 0.0)
    # The package thermal stack lays lateral devices long side along two opposite die edges, ceil(n / 2) per edge
    # with the device clearance between them (vlsr.thermal_stack._lateral_device): the die side must span them.
    outlines = [max(p["outside_outline_mm"]) for p in resources["edge_ports"] if p.get("outside_outline_mm")]
    if outlines:
        columns = math.ceil(len(outlines) / 2)
        width = max(width, columns * max(outlines) + (columns - 1) * clearance)
    if die.get("outline_mm"):                              # stated at the node itself: nothing to shrink
        if die["outline_mm"][0] < width:
            raise ValueError(f"hardware.dies.{die['name']}.outline_mm: the memory beside it needs a side of {width:g} mm, this one is {die['outline_mm'][0]:g}")
        die["node_scaling"] = {"node_nm": scaling.node, "used_node_mm2": used_node, "limited_by": "outline_mm", "rule": "the stated outline at this node"}
        return
    area = max(content, width ** 2)
    die["area_mm2"] = area
    die["node_scaling"] = {"node_nm": scaling.node, "area_45nm_mm2": area_45, "used_45nm_mm2": used_45,
                           "used_node_mm2": used_node, "content_area_mm2": content,
                           "shoreline_area_mm2": width ** 2,
                           "limited_by": "shoreline" if width ** 2 > content else "contents",
                           "rule": "area_45 x used_node / used_45, floored by the edge ports' shoreline"}


def _layout_bonds(name, area, fraction, windows, keepout, short=None):
    """Pack overlap windows on a square face with an explicit peripheral keep-out. ``short``: the shorter side of a die that is no square."""
    side = min(math.sqrt(area * fraction), (short or math.sqrt(area)) - keepout - keepout)
    x = y = row = float()
    for window in sorted(windows, key=lambda w: -w["area_mm2"]):
        width = math.sqrt(window["area_mm2"])
        if x + width > side:
            x, y, row = float(), y + row, float()
        if x + width > side or y + width > side:
            raise ValueError(f"{name}: {window['owner']} needs {window['area_mm2']:.2f} mm² overlap, "
                             f"only {max(side, 0)**2:.2f} mm² usable bond face with {keepout:g} mm edge keep-out")
        x, row = x + width, max(row, width)
    return max(side, 0)**2


def _outline_area(dies, edge_sides, ranks):
    """Construct adjacent rank boxes with outside-device rails on their allocated sides."""
    from vlsr.bus_edge import sides_of
    width, height = (max(row) for row in zip(*map(sides_of, dies.values())))
    rail = defaultdict(float)
    for sides in edge_sides.values():
        for side, ports in sides.items():
            rail[side] = max(rail[side], *(p["rail_mm"] for p in ports), float())
    return ranks * (width + rail["east"] + rail["west"]) * (height + rail["north"] + rail["south"])


def _sram_bytes(tier, sku):
    """The capacity a generated SRAM tier states, or its catalog record's."""
    path = f"hardware.tiers.{tier['name']}.size"
    size = tier["size"] if tier.get("size") is not None else sku.get("capacity")
    if size is None:
        raise ValueError(f"{path}: give the SRAM capacity (e.g. 16MiB)")
    try:
        capacity = parse_bytes(size)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError(f"{path}: give a positive finite capacity (e.g. 16MiB)")
    return capacity


def _sram(tier, sku, node, timing, *, track_trees=None, hot_sram=None, die_area_mm2=None):
    from vlsr.thermal_characterization import hot_sram_baseline

    storage = process_node(node, f"hardware.tiers.{tier['name']}.node")
    capacity = _sram_bytes(tier, sku)
    banks = _count(tier.get("regions", sku["regions"]), "SRAM regions")
    words_per_region = _count(tier.get("active_banks_per_region", sku["active_banks_per_region"]), "active SRAM banks per region")
    stock = hot_sram.get("stock_liberty", {}) if hot_sram else {}
    total_window = "idle_power_basis" in stock
    if die_area_mm2 is not None:
        # Refuse a hopelessly oversized tier before a distribution tree is sized across it: that would size
        # repeated wires over metres of silicon. A smaller excess goes on to the full area and edge checks.
        macros = td.sram(False, capacity_bytes=capacity, process=storage, distribution_regions=banks,
                         port_bits_per_cycle=banks * words_per_region * td.SRAM_WORD_BITS,
                         characterized_macro=hot_sram_baseline(hot_sram, td.SRAM_WORD_BITS) if hot_sram else None
                         )["fields"]["area_mm2"]
        if macros > MAX_SRAM_EXCESS * die_area_mm2:
            raise ValueError(f"hardware.tiers.{tier['name']}: SRAM consumes more area than the die: {macros:.1f} mm² "
                             f"of macros for {capacity:g} B, {die_area_mm2:.1f} mm² available")
    derivation = td.sram(True, capacity_bytes=capacity,
                         port_bits_per_cycle=banks * words_per_region * td.SRAM_WORD_BITS,
                         distribution_regions=banks, process=storage,
                         characterized_macro=hot_sram_baseline(hot_sram, td.SRAM_WORD_BITS) if hot_sram else None,
                         charge_distribution=not total_window, macro_area_scale=parts.sram_scale() if (parts := circuit_parts()) else 1.0)
    clock = derivation["clock_ghz"]
    if track_trees is not None:
        tree = derivation["htree"]
        track_trees[tier["name"]] = {"layer": tree["layer"], "length_mm": tree["length_mm"],
                                    "lanes": words_per_region * (td.SRAM_WORD_BITS + tree["addr_bits"])}
    m = dict(derivation["fields"])
    write_increment = derivation["macro_pj_per_bit"]["write"] - derivation["macro_pj_per_bit"]["read"]
    efficiency = sku["ideal_access_efficiency"]
    m.update(random_access_efficiency=efficiency, stream_efficiency=efficiency, io_included=False,
             access_granularity_bytes=td.SRAM_WORD_BITS / BITS_PER_BYTE,
             write_energy_pj_per_bit=(derivation["macro_pj_per_bit"]["write"] if total_window
                                      else m["energy_pj_per_bit"] + write_increment))
    m["assumptions"] = {**m.get("assumptions", {}),
        "bandwidth": f"One conflict-free stream across the stated active single-ported macros per region at {clock:g} GHz.",
        "random_access_efficiency": "Banked gathers use the aggregate port ceiling. Port oversubscription across regions is not modeled.",
        "leakage_w": "Fits to three structural macro measurements; 50 C multiplier measured on one macro.",
        "area_mm2": "Raw FreePDK45 macro placement, linear composition; upper-metal distribution outside cell area.",
    }
    indexed_schedule = None
    if tier.get("indexed_read_schedule") == "serial":
        del m["random_access_efficiency"]
        del m["assumptions"]["random_access_efficiency"]
        m["indexed_read_issue_ns"] = 1 / clock
        m["assumptions"]["indexed_read_issue_ns"] = (
            "Declared tier-wide serial scheduler issues one aligned OpenRAM 1RW word per rated SRAM cycle. "
            f"The selected design clock of {clock:g} GHz is bounded by the characterized macro minimum period. "
            "H-tree propagation is modeled separately."
        )
        indexed_schedule = {"mode": tier["indexed_read_schedule"], "design_clock_ghz": td.SRAM_CLOCK_GHZ,
                            "clock_ghz": clock, "macro_min_period_ns": derivation["macro_min_period_ns"],
                            "macro_source": derivation["macro_source"]}
    if hot_sram:
        m["assumptions"].update(leakage_w="Measured structural idle power at the installed macro's 25 °C reference.",
                                area_mm2="Emitted OpenRAM macro outline tiled by the installed macro count.")
        if stock:
            m["assumptions"]["leakage_w"] = (
                f"Stock OpenRAM {stock['simulation_scope']} idle power at the installed macro's 25 °C reference."
            )
        if total_window:
            m["assumptions"]["energy_pj_per_bit"] = (
                "Exact enabled total macro access-window supply energy per bit. The bank-local H-tree "
                "contributes modeled timing and geometry; its energy is outside the measured macro boundary."
            )
        hot_sram = {**hot_sram, "clock_ghz": clock, "max_freq_ghz": derivation["max_freq_ghz"]}
    if parts:
        parts.sram_macros[tier["name"]] = derivation
    distribution = derivation["htree"]["distribution_latency_ns"]
    if timing:
        m["latency_ns"] += distribution
        m["assumptions"]["latency_ns"] = (
            "FreePDK45 OpenRAM clock-to-data plus address and data propagation, each over the bank-local H-tree."
        )
    # Local write completion is determined by the SRAM and its H-tree even
    # when no router pipeline is declared.
    if "write_latency_ns" not in tier:
        m["write_latency_ns"] = distribution + 1 / clock
        m["assumptions"]["write_latency_ns"] = (
            "The interface completes a write at the end of one rated synchronous cycle, plus the shared "
            "address/data H-tree traversal. The OpenRAM 512 × 64 1RW Liberty minimum period supports "
            "the selected clock. It does not isolate bitcell commit time."
        )
    return m, hot_sram, indexed_schedule


def _dram(sku):
    values = {"capacity_bytes": parse_bytes(sku["capacity"]), "bandwidth_bytes_per_s": parse_bandwidth(sku["bandwidth"]),
              "channel_interleave_bytes": td.HBM_CHANNEL_INTERLEAVE_BYTES, "technology": sku["technology"],
              "source": sku["source"]}
    if sku.get("study_memory"):
        from vlsr.fabric_dram_timing import selected_profile

        profile = selected_profile(sku["technology"], sku["organization"])
        burst_bytes = profile["prefetch_beats"] * profile["bits_per_pseudochannel"] / BITS_PER_BYTE
        values.update(access_granularity_bytes=burst_bytes, stream_efficiency=1.0,
                      random_access_efficiency=1.0, assumptions={
                          "stream_efficiency": "Fully striped, continuously issuing interface ceiling.",
                          "random_access_efficiency": "Ideal prefetch service under the same interface ceiling.",
                      })
        return values
    values["assumptions"] = {}
    return values


def _install_dram_circuit(tier, sku, memory, core_parallelism, assertions, timing):
    energy, detail = install_array_energy(memory["technology"], timing, core_parallelism=core_parallelism,
                                          name=tier["name"], assertions=assertions,
                                          array_reference=sku.get("array_energy_reference"))
    memory.update(energy)
    return detail


def _reticle_inventory(amount, grid, label):
    per_region, remainder = divmod(amount, grid["rows"] * grid["columns"])
    if remainder:
        raise ValueError(f"{label} cannot be striped equally across the wafer grid")
    return per_region * grid["regions"]


def _column_spacing(tier, m):
    """memory.hbm.column_spacing knob (vlsr.hbm_knobs): jedec_hbm3 sets tCCD_S to 2 clocks of the record."""
    kind = tier.get("column_spacing")
    if kind not in (None, "design_budget") and m.get("dram_timing"):
        from vlsr.hbm_knobs import apply_column_spacing
        m["dram_timing"] = apply_column_spacing(m["dram_timing"], kind, f"hardware.tiers.{tier['name']}.column_spacing")
        m["assumptions"]["dram_timing.column_spacing"] = m["dram_timing"]["column_spacing"]
    from vlsr import accuracy, hbm_accuracy
    hbm_accuracy.apply(m, {name: value for name in accuracy.HBM if (value := accuracy.choice(name))}, tier.get("stack_dice"))


def _sram_clock(m, own_ghz, array_ghz, macro_ghz=None):
    """accuracy.corner: the macros' period at the die's corner. accuracy.sram_clock: one access a port each array clock. ``macro_ghz``: what the macros reach, where that is less."""
    from vlsr.accuracy import choice
    from vlsr.array_corrections import corner_factor
    use = (macro_ghz or own_ghz) / corner_factor()
    if choice("sram_clock") and array_ghz:
        use = min(use, array_ghz)
    if use >= own_ghz:
        return
    for key in ("bandwidth_bytes_per_s", "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s"):
        if m.get(key) is not None:
            m[key] *= use / own_ghz
    m["assumptions"]["bandwidth"] = m["assumptions"].get("bandwidth", "") + f" Used at {use:.4g} GHz (accuracy.sram_clock, accuracy.corner)."


def node_scaling_at():
    from vlsr import node_scaling
    return node_scaling.active().node if node_scaling.active() else 45


def _bus_cross_section(stacked, host, tiers):
    """accuracy.bus_cross_section: the layers whose tracks on one die side carry the bus. A stacked memory lands over the die, not at an edge."""
    from vlsr import node_scaling
    from vlsr.accuracy import choice
    layers = choice("bus_cross_section")
    if not layers or stacked:
        return {}
    scaling = node_scaling.active()
    if layers == "asap7_m9" and (scaling is None or scaling.node != 7) and not (scaling and scaling.node == 5 and choice("bus_edge") == "stacks"):
        raise ValueError("accuracy.bus_cross_section: asap7_m9 is a 7 nm wire; use m8 or m8_m10" + (", or let this chip borrow it with bus_edge: stacks" if scaling and scaling.node == 5 else ""))
    from vlsr.bus_edge import edge
    return {"cross_section": layers, **(edge(host, tiers) if choice("bus_edge") else {})}


def _tier_fields(tier):
    _keys(tier, ["name", "technology", "attachment", "host"],
          ["instances", "size", "regions", "active_banks_per_region", "classes", "auto_classes", "holds", "staged_through",
           "staging_buffer_bytes", "length_mm", "channel_interleave_bytes", "dram_timing_overrides", "source", "assumptions",
           "controller_pipeline", "request_path", "initial_row_state", "write_latency_ns", "stack_dice", "node", "rates",
           "indexed_read_schedule", "hbm3_phy_timing", "endpoint_characterization", "dq_transition_characterization",
           "clocked_hbm_characterization", "device_outline_mm", "bank_mapping", "wide_io", "controller_slice",
           "column_spacing"])
    for key in ("classes", "auto_classes"):
        if key in tier:
            known = get_args(TensorClass)
            unknown = ([] if isinstance(tier[key], (list, tuple)) else [tier[key]]) or [
                c for c in tier[key] if not isinstance(c, str) or c not in known]
            if unknown:
                raise ValueError(f"hardware.tiers.{tier['name']}.{key}: list tensor classes from "
                                 f"{', '.join(known)}; got {unknown[0]!r}")
    if "hbm3_phy_timing" in tier and not isinstance(tier["hbm3_phy_timing"], dict):
        raise ValueError(f"hardware.tiers.{tier['name']}.hbm3_phy_timing: give an assembled timing record")
    if "controller_pipeline" in tier and not isinstance(tier["controller_pipeline"], dict):
        raise ValueError(f"tiers.{tier['name']}.controller_pipeline: give a controller mapping")
    if "request_path" in tier and (not isinstance(tier["request_path"], (list, tuple)) or
                                   any(not isinstance(link, str) or not link for link in tier["request_path"])):
        raise ValueError(f"tiers.{tier['name']}.request_path: list declared link names in route order")


def _level(tier, dies, used, timing=None, host_clock_ghz=None, wafer_grid=None, placement=None, *, shared_clock=True,
           assertions=None, sram_characterization=None):
    if tier.get("kind") == "cache":
        return _cache_level(tier, dies, used, timing, host_clock_ghz, placement, wafer_grid, shared_clock=shared_clock)
    _tier_fields(tier)
    sku = _sku(tier["technology"], "memory")
    medium = _sku(tier["attachment"], "attachments")
    from vlsr.design_attachments import carries

    if not carries(tier["attachment"], tier["technology"], sku["attachments"]):
        raise ValueError(f"hardware.tiers.{tier['name']}.attachment: {tier['technology']} cannot use "
                         f"{tier['attachment']} ({medium['kind']}); choose {sku['attachments']} "
                         f"or a supported declaration")
    host = tier["host"]
    if host not in dies:
        raise ValueError(f"{tier['name']}: host {host!r} is not a declared die")
    die = dies[host]
    if "wide_io" in tier:
        tier = _wide_io_tier(tier, medium)
    rated = "rates" in tier
    if "indexed_read_schedule" in tier and (tier["indexed_read_schedule"] != "serial" or
                                             rated or sku["backend"] != "openram"):
        raise ValueError(f"hardware.tiers.{tier['name']}.indexed_read_schedule: use serial for a generated OpenRAM tier")
    host_process = process_node(die["node"], f"hardware.dies.{host}.node")
    storage = _tier_process(tier, sku, medium, die)
    if wafer_grid is not None:
        if sku["backend"] != "openram" or tier["attachment"] != "on_die" or tier.get("staged_through"):
            raise ValueError("wafer-stitch mesh currently requires all tiers to be local SRAM without intermediary stages")
        field = f"hardware.tiers.{tier['name']}"
        regions = _count(tier.get("regions") if rated else tier.get("regions", sku["regions"]), f"{field}.regions")
        active_regions = _reticle_inventory(regions, wafer_grid, f"{field}.regions")
        if not rated:
            size = _sram_bytes(tier, sku)
            tier = {**tier, "size": _reticle_inventory(size, wafer_grid, f"{field}.size"), "regions": active_regions}

    if not isinstance(tier.get("assumptions") or {}, Mapping):
        raise ValueError(f"hardware.tiers.{tier['name']}.assumptions: expected a mapping of assumption names to values")
    instances = _count(tier.get("instances", catalog()["layout"]["default_instances"]), "memory instances")
    if sku["backend"] != "openram" and set(tier) & {"size", "regions", "active_banks_per_region"}:
        raise ValueError(f"{tier['technology']} fixes device capacity and per-device bandwidth; set instances instead")
    if placement:
        tier = placement.attachment(tier, medium)
    length, reach = attachment_length(medium, tier, f"hardware.tiers.{tier['name']}")
    length = float(length)
    if not math.isfinite(length) or length < 0 or (reach is not None and length > reach):
        path = f"tiers.{tier['name']}.length_mm" if placement else tier["name"]
        raise ValueError(f"{path}: {length:g} mm exceeds {tier['attachment']} reach")
    local = medium["geometry"] == "local"
    tier_path = f"hardware.tiers.{tier['name']}"
    if local and "endpoint_characterization" in tier:
        raise ValueError(f"{tier_path}.endpoint_characterization: requires a physical attachment link")
    if sku.get("requires_rates") and not rated:
        raise ValueError(f"hardware.tiers.{tier['name']}.rates: declare the installed device rates and geometry")
    hot_sram = indexed_schedule = None
    if not rated and sku["backend"] == "openram" and sram_characterization:
        from vlsr.thermal_characterization import FIELD, hot_sram_record, read_table

        where = f"{FIELD}.memory:{tier['name']}"
        table, digest = read_table(Path(sram_characterization["file"]), where)
        hot_sram = hot_sram_record(table, digest, sram_characterization, f"{where}.file")
    if rated:
        from vlsr.mixed_hardware import installed_dram, rate_memory

        conflict = sorted(tier.keys() & {"size", "regions", "active_banks_per_region", "dram_timing_overrides"})
        if wafer_grid:
            conflict = [key for key in conflict if key != "regions"]
        if conflict:
            raise ValueError(f"hardware.tiers.{tier['name']}.rates: incompatible with {conflict}")
        record, m = rate_memory(tier, sku, external=not local)
        if wafer_grid:
            m["capacity_bytes"] = _reticle_inventory(m["capacity_bytes"], wafer_grid,
                                                     f"hardware.tiers.{tier['name']}.rates.capacity")
            for key in ("bandwidth_bytes_per_s", "area_mm2", "leakage_w", "read_ceiling_bytes_per_s",
                        "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s"):
                if m.get(key) is not None:
                    m[key] = m[key] / regions * active_regions
    elif sku["backend"] == "openram":
        m, hot_sram, indexed_schedule = _sram(
            tier, sku, storage.name, timing, track_trees=placement.track_trees if placement else None, hot_sram=hot_sram,
            die_area_mm2=die["area_mm2"])
    else:
        m = _dram(sku)
    if not rated and sku["backend"] == "openram" and die["role"] == "logic":
        sram_ghz = macro_ghz = hot_sram["clock_ghz"] if hot_sram else td.SRAM_CLOCK_GHZ
        if bitline := accuracy_choice("sram_bitline"):
            from vlsr import sram_bitline
            if hot_sram:
                raise ValueError(f"accuracy.sram_bitline: hardware.tiers.{tier['name']} has a macro characterized on its own; the option corrects the macros of the OpenRAM table")
            sram_bitline.weigh(m, bitline)
            macro_ghz = sram_bitline.macro_ghz(bitline, sram_ghz)
        if held := accuracy_choice("sram_leakage"):
            from vlsr import node_scaling
            from vlsr.sram_cell import hold_less
            if hot_sram or node_scaling.active() or accuracy_choice("sram_cell"):
                raise ValueError(f"accuracy.sram_leakage: hardware.tiers.{tier['name']}: the option is for the macros of the OpenRAM table at 45 nm with the cell as built (no accuracy.sram_cell)")
            macro_ghz = hold_less(m, held, macro_ghz, bitline)
        _sram_clock(m, sram_ghz, host_clock_ghz, macro_ghz)
        if cell := accuracy_choice("sram_cell"):
            from vlsr.sram_cell import widen
            widen(m, cell)
        if parts := circuit_parts():
            parts.sram(m, tier["name"], macro_ghz, host_clock_ghz)
    if not rated and sku.get("source") and sku["backend"] == "openram":
        m["source"] = f"{sku['source']} {m['source']}"
    bandwidth = m["bandwidth_bytes_per_s"]
    area = m.get("area_mm2", float())
    key = f"memory.{sku.get('catalog_name', tier['technology'])}"
    geometry = hbm_geometry(sku)
    if geometry:
        area = (placement.device_footprint_mm2(tier["name"]) if placement else
                geometry["stack_max_width_mm"] * geometry["stack_max_length_mm"])
        if "route_circuit" in medium and (pitch := geometry.get("minimum_pitch_um")):
            medium = {**medium, "route_circuit": {**medium["route_circuit"], "bump_pitch_um": pitch,
                                                "source": geometry["source"]}}
    elif "footprint_mm2" in sku:
        area = _catalog_default(key, sku, "footprint_mm2", "mm²")
    if medium["kind"] == "interposer_25d" and area:
        gap = layout_default("interposer_device_clearance_mm", "mm")
        if length < gap:
            raise ValueError(f"{tier['name']}: interposer route {length:g} mm crosses a {gap:g} mm die clearance")
    edge = _catalog_default(key, sku, "edge_mm", "mm") if "edge_mm" in sku else float()
    physical_lanes = (record["data_io_bits"] if rated else sku.get("io_bits")) if not local else None
    if medium.get("declared") and physical_lanes is None:
        physical_lanes = _port_count(bandwidth, medium["gbps_per_lane"])
    reserved_lanes = physical_lanes if medium.get("declared") else sku.get("io_bits")
    reservations = _port_geometry(used, medium, host, bandwidth, instances, tier["name"],
                                  lanes=reserved_lanes, edge_floor=edge, overlap=area,
                                  outside_area=area if medium["kind"] == "interposer_25d" else 0,
                                  outside_outline_mm=(tier.get("device_outline_mm")
                                                      if medium["kind"] == "interposer_25d" else None))
    if local:
        used[host]["on_die_mm2"] += area * instances
        used[host]["on_die_tiers"].append(tier["name"])
    staging = {name: parse_bytes(amount) for name, amount in tier.get("staging_buffer_bytes", {}).items()}
    m.update({key: tier[key] for key in ("controller_pipeline", "request_path", "initial_row_state", "write_latency_ns")
              if key in tier})
    m.update(name=tier["name"], holds=tier.get("holds", []), staged_through=tier.get("staged_through", []),
             staging_buffer_bytes=staging,
             technology=sku["technology"], location=(("on_die" if die["role"] == "logic" else "stacked_3d") if local else
             "stacked_3d" if medium["geometry"] == "area" else
             "package_25d" if medium["kind"] == "interposer_25d" else "off_package"))
    for key in ("capacity_bytes", "bandwidth_bytes_per_s", "leakage_w"):
        if m.get(key) is not None:
            m[key] *= instances
    dram_energy = None
    study_device = None
    # The configured SRAM banks have single shared ports, and DRAM reads and writes share DQ.
    if rated:
        for key in ("read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s", "shared_ceiling_bytes_per_s"):
            if m.get(key) is not None:
                m[key] *= instances
    if m.get("shared_ceiling_bytes_per_s") is None:
        m["shared_ceiling_bytes_per_s"] = m["bandwidth_bytes_per_s"]
    if rated and not local:
        m["dram_timing"] = installed_dram(tier, record, m, instances)
        _column_spacing(tier, m)
        circuit_path = f"memory.{tier['name']}.dram_circuit"
        has_circuit = assertions is not None and circuit_path in assertions.entries
        single_device = record["data_io_bits"] == record["device_io_bits"]
        authored_energy = m["io_included"] or any(
            m.get(field) is not None for field in ("energy_pj_per_bit", "write_energy_pj_per_bit",
                                                   "activation_energy_pj_per_page", "leakage_w"))
        if has_circuit and not single_device:
            raise ValueError(f"hardware.tiers.{tier['name']}.rates: dram_circuit requires one command-addressed "
                             "device per rated instance. Declare sourced rank energy in rates for parallel devices.")
        if has_circuit and authored_energy:
            raise ValueError(f"hardware.tiers.{tier['name']}.rates: choose either authored energy or dram_circuit")
        if single_device and not authored_energy:
            dram_energy = _install_dram_circuit(tier, sku, m, 1, assertions, m["dram_timing"])
        m.setdefault("access_granularity_bytes", m["dram_timing"]["organization"]["burst_bytes"])
        if medium.get("declared") and m.get("latency_ns") is None:
            waits = m["dram_timing"]["timings_ns"]
            m["latency_ns"] = waits["tRCD_read"] + waits["tCL"]
            m["assumptions"]["latency_ns"] = "First data from a precharged bank: DRAM tRCD(read) plus tCL."
        if placement and m.get("channel_interleave_bytes") is None:
            m["channel_interleave_bytes"] = m["dram_timing"]["organization"]["burst_bytes"]
            m["assumptions"]["channel_interleave_bytes"] = (
                "Placed rate-tier channel rotation advances once per DRAM burst unless a stripe is declared.")
    elif sku["backend"] == "openram":
        if local:
            m["addressable_regions"] = _count(tier.get("regions", sku["regions"]), "SRAM regions") * instances
        if {"dram_timing_overrides", "channel_interleave_bytes"} & tier.keys():
            raise ValueError(f"{tier['name']}: DRAM timings and channel striping apply only to a DRAM technology")
    elif sku.get("study_memory"):
        overrides = tier.get("dram_timing_overrides")
        if overrides is not None:
            path = f"hardware.tiers.{tier['name']}.dram_timing_overrides"
            if not isinstance(overrides, Mapping) or set(overrides) - {"temperature"}:
                raise ValueError(f"{path}: only temperature is supported with an interface ceiling")
        study_device = derive_dram_timing(
            sku["technology"], bandwidth * instances, instances=instances, io_bits=sku["io_bits"],
            instance_capacity_bytes=parse_bytes(sku["capacity"]), device_population=sku.get("organization"),
            overrides=overrides, override_path=f"hardware.tiers.{tier['name']}.dram_timing_overrides",
        )
        dram_energy = _install_dram_circuit(tier, sku, m, 1, assertions, study_device)
        m["dram_energy_timing"] = study_device
    else:
        qualify_device_record(tier.get("dram_timing_overrides"), f"hardware.tiers.{tier['name']}.dram_timing_overrides")
        m["dram_timing"] = derive_dram_timing(
            sku["technology"], m["bandwidth_bytes_per_s"], instances=instances, io_bits=sku["io_bits"],
            instance_capacity_bytes=parse_bytes(sku["capacity"]), overrides=tier.get("dram_timing_overrides"),
            device_population=sku.get("organization"),
            override_path=f"hardware.tiers.{tier['name']}.dram_timing_overrides",
        )
        if assertions:
            compiled = {"name": tier["name"], "dram_timing": m["dram_timing"]}
            resolved, = assertions.overlay({"memory": [compiled]}, only={"memory"},
                                           only_fields={"dram_timing"})["memory"]
            m["dram_timing"] = resolved["dram_timing"]
        _column_spacing(tier, m)
        population = sku.get("organization", {})
        parallel_devices = population["components_per_instance"] if population.get("layout") == "parallel_rank" else 1
        dram_energy = _install_dram_circuit(tier, sku, m, parallel_devices, assertions, m["dram_timing"])
        m["source"] += f" {m['dram_timing']['source']}"
        m.setdefault("initial_row_state", "precharged")
        m["assumptions"]["initial_row_state"] = (
            "The reference first transaction starts with a precharged bank. Select another row state when specified.")
        m["access_granularity_bytes"] = m["dram_timing"]["organization"]["burst_bytes"]
        stripe_setting = tier.get("channel_interleave_bytes", m["channel_interleave_bytes"])
        if type(stripe_setting) not in (int, float, str):
            raise ValueError(f"{tier['name']}: channel_interleave_bytes must be a byte count")
        stripe = parse_bytes(stripe_setting)
        if not math.isfinite(stripe) or stripe <= 0 or stripe % m["access_granularity_bytes"]:
            raise ValueError(f"{tier['name']}: channel_interleave_bytes must be positive and a multiple of "
                             f"the {m['access_granularity_bytes']:g} B device burst")
        m["channel_interleave_bytes"] = stripe
        m["assumptions"].pop("access_granularity_bytes", None)
        m["assumptions"]["channel_interleave_bytes"] = (
            "Controller mapping stripes contiguous addresses across channels at this interval. "
            "Use the mapped address granule of the target controller.")
        for key in ("stream_efficiency", "stream_efficiency_read", "stream_efficiency_write",
                    "random_access_efficiency"):
            m.pop(key, None)
            m["assumptions"].pop(key, None)
    if "stack_dice" in tier:
        if medium["geometry"] not in ("edge", "area"):
            raise ValueError(f"hardware.tiers.{tier['name']}.stack_dice requires a thermally attached device")
        _count(tier["stack_dice"], f"hardware.tiers.{tier['name']}.stack_dice")
    device_outline = tier.get("device_outline_mm")
    if device_outline is not None:
        field = f"hardware.tiers.{tier['name']}.device_outline_mm"
        if medium["geometry"] not in ("edge", "area") or not isinstance(device_outline, list) or len(device_outline) != 2:
            raise ValueError(f"{field}: give the width and height of one attached device")
        width, height = (_positive(value, field) for value in device_outline)
        if not math.isclose(width * height, area):
            raise ValueError(f"{field}: the outline must match the area per device")
        device_outline = [width, height]
    m["area_mm2"] = area * instances
    link = None
    phase = None
    phy_timing = tier.get("hbm3_phy_timing")
    phy_path = f"hardware.tiers.{tier['name']}.hbm3_phy_timing"
    capture = tier.get("dq_transition_characterization")
    capture_path = f"{tier_path}.dq_transition_characterization"
    clocked = tier.get("clocked_hbm_characterization")
    clocked_path = f"{tier_path}.clocked_hbm_characterization"
    if "dq_transition_characterization" in tier and (local or dram_energy is None or capture is None):
        raise ValueError(f"{capture_path}: requires a routed DRAM attachment with separate array energy")
    if "clocked_hbm_characterization" in tier and (
            local or dram_energy is None or clocked is None or sku["backend"] != "hbm"):
        raise ValueError(f"{clocked_path}: requires a routed HBM attachment with separate array energy")
    if phy_timing is not None and (local or m.get("dram_timing", {}).get("technology") != "hbm3"):
        raise ValueError(f"{phy_path}: requires a supported, routed JESD238A HBM3 attachment")
    if not local:
        m["link"] = f"{tier['name']}_attachment"
        link = _link(medium, bandwidth * instances, length, physical_lanes * instances if physical_lanes else None,
                     ports=instances, nodes=(die["node"],), technology=_offdie_wiring(host_process))
        route = link.get("link_circuits", {}).get("routed_lane")
        # Installed lanes draw standby whether or not they carry traffic. Explicit inputs win.
        apply_lane_standby_default(
            link, medium, technology=(m.get("dram_timing") or study_device or {}).get("technology"),
            explicit=rated or "leakage_w_per_lane" in (tier.get("endpoint_characterization") or {}) or bool(
                assertions and f"links.{m['link']}.leakage_w_per_lane" in assertions.entries))
        if sku["backend"] == "hbm" and link.get("energy_pj_per_bit") is not None and (phy := accuracy_choice("hbm_phy")):
            from vlsr import hbm_phy
            hbm_phy.add(link, phy)
            used[host]["additional_phy_mm2"] += hbm_phy.LANE_MM2 * instances * m["dram_timing"]["io_bits_per_instance"]
        if sku["backend"] == "hbm" and (parts := circuit_parts()):
            parts.phy_link(link, instances * m["dram_timing"]["io_bits_per_instance"], used[host])
        if dram_energy is not None:
            if route is not None:
                dram_energy["routed_channel"] = {field: route[field]
                                                  for field in ("source", "c_ground_ff", "c_coupling_ff")}
            dq_override = dram_energy.get("dq_model") or clocked or (
                assertions and f"links.{m['link']}.energy_pj_per_bit" in assertions.entries)
            # A characterized endpoint prices the whole DQ channel once. So does a declared lane circuit
            # while the device circuit is not asserted, as with authored device energy.
            circuit_asserted = assertions is not None and f"memory.{tier['name']}.dram_circuit" in assertions.entries
            declared_lane = "derive" in medium and not circuit_asserted
            # A routed lane circuit or an endpoint energy budget declares the installed lane price the same way,
            # unless the device record already prices DQ.
            price_timing = m.get("dram_timing") or study_device or {}
            # A rated tier qualifies only when its stated energy excludes the attachment PHY.
            rated_io = rated and (m.get("io_included") or m.get("drives_link"))
            lane_priced = not (circuit_asserted or rated_io or dram_energy.get("dq_energy")
                               or price_timing.get("dq_energy")) and (
                "route_circuit" in medium or "energy" in (medium.get("endpoint_budget") or {}))
            if ("lumped_endpoint" in medium or declared_lane or lane_priced) and not dq_override and (
                    link.get("energy_pj_per_bit") is not None):
                if lane_priced and "route_circuit" in medium:
                    basis = link["assumptions"]["energy_pj_per_bit"]
                    device = (hbm_device_dq_estimate(tier["technology"], sku.get("organization"),
                                                     link.get("activity", td.DATA_ACTIVITY))
                              if sku["backend"] == "hbm" else None)
                    if device is None:
                        link["assumptions"]["energy_pj_per_bit"] = (
                            "Engineering estimate using the routed lane for the DQ interface. "
                            "Additional endpoint circuitry is outside this estimate. " + basis)
                    else:
                        # The routed lane prices the host PHY and route. The device side completes the DQ path once.
                        link["energy_pj_per_bit"] += device["pj_per_bit"]
                        if link.get("fixed_pj_per_bit") is not None:
                            link["fixed_pj_per_bit"] += device["pj_per_bit"]
                        link["assumptions"]["energy_pj_per_bit"] = (
                            "Engineering estimate of the complete DQ path: the routed host lane plus the device "
                            f"base-die PHY and TSV path ({device['pj_per_bit']:.4g} pJ/bit). " + basis)
                        leakage_asserted = bool(
                            assertions and f"links.{m['link']}.leakage_w_per_lane" in assertions.entries) or (
                            "leakage_w_per_lane" in (tier.get("endpoint_characterization") or {}))
                        if not leakage_asserted:
                            link["leakage_w_per_lane"] = (link.get("leakage_w_per_lane") or 0.0) + device["idle_w_per_lane"]
                            link["assumptions"]["leakage_w_per_lane"] = (
                                f"{link['assumptions'].get('leakage_w_per_lane') or ''} Plus {device['idle_basis']}"
                            ).strip()
                        link.setdefault("link_circuits", {})["hbm_device_dq_estimate"] = device
                dram_energy["dq_attachment_pj_per_bit"] = link["energy_pj_per_bit"]
                dram_energy["dq_attachment_source"] = (link["source"] if declared_lane
                                                       else link["assumptions"]["energy_pj_per_bit"])
                close_dq_gap(dram_energy, f"memory.{tier['name']}.dram_circuit.dq")
            else:
                # The attachment's generic endpoint coefficient already includes
                # channel and terminal switching. Replace that price as a unit.
                for key in ("energy_pj_per_bit", "fixed_pj_per_bit", "switching_pj_per_toggle", "coupling_pj_per_toggle"):
                    link[key] = None
                if rated:
                    link["leakage_w_per_lane"] = None
                    link["assumptions"]["leakage_w_per_lane"] = (
                        "Installed endpoint idle needs a sourced attachment assertion.")
                link["assumptions"]["energy_pj_per_bit"] = (
                    f"DQ price comes from memory.{tier['name']}.dram_circuit.dq or a sourced attachment assertion.")
            if dq_model := dram_energy.pop("dq_model"):
                price_timing = m.get("dram_timing") or study_device
                dq_price = dq_energy(dq_model, route, f"asserted.memory.{tier['name']}.dram_circuit")
                price_timing["dq_energy"] = dram_energy["dq_energy"] = dq_price
                if assertions and f"links.{m['link']}.energy_pj_per_bit" in assertions.entries:
                    raise ValueError(f"asserted.links.{m['link']}.energy_pj_per_bit: DQ energy is already derived")
            if capture is not None or clocked is not None:
                identity = {"host": host, "host_node": die["node"], "medium": tier["attachment"],
                            "stack": tier["technology"], "route_mm": length,
                            "rate_gbps": route["installed_lane_gbps"] if route is not None else None}
            if capture is not None:
                dram_energy["dq_transition_characterization"] = dq_transition_characterization(
                    capture, identity, route, capture_path)
            if clocked is not None:
                measured = clocked_hbm_characterization(clocked, identity, route, clocked_path)
                dram_energy["clocked_hbm_characterization"] = measured
                if "energy_model" in measured:
                    price_timing = m.get("dram_timing") or study_device
                    assertion_path = f"links.{m['link']}.energy_pj_per_bit"
                    if (assertions and assertion_path in assertions.entries) or "dq_energy" in price_timing:
                        raise ValueError(f"{clocked_path}: the attachment already has a DQ energy price")
                    price_timing["dq_energy"] = dram_energy["dq_energy"] = clocked_hbm_dq_energy(
                        measured, price_timing, clocked_path)
                    close_dq_gap(dram_energy, f"memory.{tier['name']}.dram_circuit.dq")
                    link["assumptions"]["energy_pj_per_bit"] = (
                        f"Directional nominal burst work for memory.{tier['name']}, from {clocked_path}.")
        if sku["backend"] == "hbm" and route and "analytical_lane_rate_below_declared_dq_rate" in link.get(
                "timing_unknown", ()):
            raise ValueError(f"hardware.tiers.{tier['name']}.length_mm: {length:g} mm supports "
                             f"{route['modeled_rate_gbps']:g} Gb/s per lane, below the installed "
                             f"{route['installed_lane_gbps']:g} Gb/s. Shorten the route or select a slower interface")
        dram = m.get("dram_timing") or study_device
        phase = None
        if timing or dram:
            if dram:
                attachment = {
                    "host": host, "host_node": die["node"], "medium": tier["attachment"],
                    "stack": tier["technology"], "instances": instances, "route_mm": length,
                } if phy_timing is not None else None
                phase = device_phase_timing(link, dram, attached=bool(m.get("dram_timing")),
                                            phy_timing=phy_timing, attachment=attachment, phy_path=phy_path)
            if phase is None:
                apply_phy_timing(link, medium, length, corner=timing or "compact")
        if "phy_clock_handoff" in link.get("timing_unknown", ()):
            record_clock_boundary(link, "phy_clock_handoff")
        if "endpoint_characterization" in tier:
            apply_endpoint_characterization(link, tier, tier_path, flight_ns=length / propagation_velocity(medium))
        if timing or dram:
            charge_local_link_estimates(link, medium.get("catalog_key", f"attachments.{tier['attachment']}"),
                                        corner=timing, clock_ghz=host_clock_ghz, medium=medium)
        if dram and "latency_ns" not in m and not sku.get("read_service_requires_assertion"):
            times = dram["timings_ns"]
            m["latency_ns"] = times["tRCD_read"] + times["tCL"]
            m["assumptions"]["latency_ns"] = ("Precharged bank to first data at the device pins. "
                "The completion path adds the LiteDRAM controller pipeline, DFI phase alignment and routed PHY.")
            if pins := (phase or {}).get("hbm3_pins"):
                m["latency_ns"] += pins["read"]["valid_by_after_rl_ns"]
                m["assumptions"]["latency_ns"] += " Includes the conditional JESD238A bump valid-by budget."
    else:
        m.pop("link", None)
        if timing and die["role"] == "logic" and not rated:
            m.setdefault("request_path", [])
            m.setdefault("controller_pipeline", controller_pipeline(
                timing, hot_sram["clock_ghz"] if hot_sram else td.SRAM_CLOCK_GHZ, host_clock_ghz=host_clock_ghz,
                device_links=0, dram=False, shared_clock=shared_clock,
            ))
    if tier.get("source"):
        m["source"] = f"{m.get('source', '')} Configuration: {tier['source']}".strip()
    detail = {"delivery": "bank-local SRAM H-tree" if local else "controller to bank-local ports",
              "technology": sku.get("catalog_name", tier["technology"]), "attachment": tier["attachment"], "host": host,
              "instances": instances, "route_mm": length, "max_reach_mm": reach,
              "area_mm2": area * instances, "latency_ns": m.get("latency_ns"),
              "source": m.get("source", ""), "assumptions": {
                  **sku.get("assumptions", {}), **m["assumptions"], **(tier.get("assumptions") or {}),
              },
              "bank_regions": tier.get("regions", sku["regions"]) if not rated and sku["backend"] == "openram" else None,
              "bank_stripe_bytes": (tier.get("regions", sku["regions"]) * td.SRAM_WORD_BITS / BITS_PER_BYTE
                                    if not rated and sku["backend"] == "openram" else None),
              **reservations}
    if device_outline is not None:
        detail["device_outline_mm"] = device_outline
    elif geometry and not placement:
        detail["device_outline_mm"] = [geometry["stack_max_width_mm"], geometry["stack_max_length_mm"]]
    if "bank_mapping" in tier:
        from vlsr.stacked_delivery import MAPPINGS

        if tier["bank_mapping"] not in MAPPINGS:
            raise ValueError(f"hardware.tiers.{tier['name']}.bank_mapping: one of {MAPPINGS}")
        detail["bank_mapping"] = tier["bank_mapping"]
    if hot_sram:
        detail["sram_macro"] = {key: value for key, value in hot_sram.items() if key != "rows"}
    if indexed_schedule:
        detail["indexed_read_schedule"] = indexed_schedule
    if dram_energy is not None:
        detail["dram_energy"] = dram_energy
    if "organization" in sku:
        detail["device_organization"] = sku["organization"]
    if device_class := sku.get("device_class"):
        detail["device_class"] = device_class
    if "stack_dice" in tier:
        detail["stack_dice"] = tier["stack_dice"]
    if rated:
        detail["authored_rates"] = record
        if wafer_grid:
            detail.update(bank_regions=active_regions,
                          bank_stripe_bytes=active_regions * td.SRAM_WORD_BITS / BITS_PER_BYTE)
    if study_device:
        detail["study_memory"] = True
        detail["controller_device"] = study_device
    proxies = {**_proxy_inputs(sku.get("proxy_inputs", {})), **_proxy_inputs(medium.get("proxy_inputs", {}))}
    if proxies:
        detail["proxy_inputs"] = proxies
    if link:
        detail["phy"] = {"lanes": link["lanes"], "lane_rate_gbps": link.get("lane_rate_gbps", medium.get("gbps_per_lane")),
                         "scope": "per rank; " + ("published device data lanes" if physical_lanes
                                                   else "parallel lanes sized to allocated payload bandwidth")}
        if geometry and route:
            lane = route
            organization = sku["organization"]
            phy = hbm_phy_area(geometry, organization["channels_per_instance"], organization["dq_bits_per_channel"],
                               lane["cell_area_um2_per_lane"])
            width, length_mm = hbm_placement_minimum_mm(geometry)
            field = "stack_bump_map_mm2_per_stack" if "columns" in geometry else "minimum_stack_package_mm2"
            detail["phy"].update(phy, **{field: width * length_mm},
                                 route_basis="floorplan" if placement else "design route length")
            landing = phy["interface_area_mm2_per_stack"]
            for port in used[host]["edge_ports"]:
                if port["owner"] == tier["name"]:
                    port["minimum_landing_mm2"] = landing
            used[host]["phy_landing_mm2"] += landing * instances
    if "node" in tier:
        detail["node"] = storage.name
    if phase:
        detail["memory_interface"] = phase
        if phy_timing is not None:
            detail["installed_hbm3_attachment"] = attachment
    return m, link, detail


def _tier_process(tier, sku, medium, die):
    field = f"hardware.tiers.{tier['name']}.node"
    if sku["backend"] != "openram":
        if "node" in tier:
            raise ValueError(f"{field}: this memory device uses the process of its declared memory technology")
        return None
    host_node = process_node(die["node"], f"hardware.dies.{die['name']}.node")
    value = tier.get("node", host_node.name)
    if medium["geometry"] == "local":
        return on_die_node(value, host_node, field)
    return process_node(value, field)


def _cache_level(tier, dies, used, timing, host_clock_ghz, placement, wafer_grid, *, shared_clock):
    from vlsr.cache_tier import characterize, geometry

    _keys(tier, ["name", "kind", "host", "size", "cache", "arrays"], ["source", "scope", "wafer_reticle"])
    name = tier["name"]
    path = f"tiers.{name}"
    host = tier["host"]
    if host not in dies or dies[host]["role"] != "logic":
        raise ValueError(f"{path}.host: cache must be on the consuming logic die")
    if type(tier["size"]) not in (str, int, float):
        raise ValueError(f"{path}.size: expected a byte count")
    try:
        size = parse_bytes(tier["size"])
    except ValueError as exc:
        raise ValueError(f"{path}.size: {exc}") from exc
    config = geometry(tier["cache"], size, f"{path}.cache")
    memory = characterize(config, size, tier["arrays"], dies[host]["node"], f"{path}.arrays")
    memory.update(name=name, kind="cache", location="on_die", cache=tier["cache"], staged_through=[],
                  io_included=False, scope=tier.get("scope", "per_chip"))
    if timing:
        memory["request_path"] = []
        pipeline = controller_pipeline(
            timing, tier["arrays"]["clock_ghz"], host_clock_ghz=host_clock_ghz,
            device_links=len(memory["request_path"]), dram=False, shared_clock=shared_clock)
        pipeline["source"] = "Cache requests enter the declared array clock domain before tag and data service."
        memory["controller_pipeline"] = pipeline
    if tier.get("source"):
        memory["source"] += f" Configuration: {tier['source']}"
    area = memory["area_mm2"]
    used[host]["on_die_mm2"] += area
    used[host]["on_die_tiers"].append(name)
    detail = {"delivery": "serial tag and data arrays on the consuming die",
              "technology": "sram", "attachment": "on_die", "host": host, "instances": 1,
              "area_mm2": area, "latency_ns": memory["latency_ns"], "source": memory["source"],
              "cache": memory["cache_array"], "bank_regions": 1 if placement else None,
              "bank_stripe_bytes": config.line_bytes if placement else None}
    if placement:
        detail["delivery"] = "placed cache island reached through the consuming array-side hub"
    if wafer_grid is not None:
        reticles = [(region["row"], region["column"]) for region in wafer_grid["reticles"]]
        reticle = tier.get("wafer_reticle", reticles[0])
        if (not isinstance(reticle, (tuple, list)) or len(reticle) != len(reticles[0])
                or any(type(coordinate) is not int for coordinate in reticle) or tuple(reticle) not in reticles):
            raise ValueError(f"{path}.wafer_reticle: expected the row and column of an installed reticle")
        detail["wafer_reticle"] = tuple(reticle)
        detail["delivery"] = "fixed tagged island on the reticle mesh"
    elif "wafer_reticle" in tier:
        raise ValueError(f"{path}.wafer_reticle: requires system.wafer_stitch")
    return memory, None, detail


def _minimum_ports(topology, group):
    if topology == "fully_connected":
        return group - 1
    if topology == "switch":
        return catalog()["layout"]["switch_minimum_peer_ports"]
    if topology == "ring":
        return min(2, group - 1)
    if topology in {"torus2d", "torus3d", "mesh2d"}:
        from vlsr.backends.builtin import default_dims

        return sum(min(2, side - 1) for side in default_dims(group, topology))
    raise ValueError(f"unknown logic network topology {topology!r}")


def with_network_energy(link, declaration, path):
    """A timing-only installation can leave the link price explicitly unknown."""
    enabled = declaration.get("price_energy", True)
    if type(enabled) is not bool:
        raise ValueError(f"{path}.price_energy: expected a Boolean")
    if enabled:
        return
    link.update(energy_pj_per_bit=None, fixed_pj_per_bit=None, switching_pj_per_toggle=None)
    link["assumptions"]["energy_pj_per_bit"] = "The declaration does not use the attachment's energy estimate."


def _network_fields(network, field):
    if not isinstance(network, Mapping):
        raise ValueError(f"{field}: expected a mapping")
    if "endpoint_profile" in network:
        raise ValueError(f"{field}.endpoint_profile: unrecognized field")
    try:
        _keys(network, ["attachment", "host", "lanes", "lane_gbps", "links_per_chip", "topology"],
              ["reach_mm", "length_mm", "source", "assumptions", "endpoint_energy_split", "switch_forwarding", "price_energy", "transfer_clock_ghz",
               "shared_directions", "interposer_pitch_um", "endpoint_characterization", "fiber_type"])
    except ValueError as exc:
        raise ValueError(f"{field}: {exc}") from None
    for name in ("host", "attachment", "topology"):
        if not isinstance(network[name], str) or not network[name]:
            raise ValueError(f"{field}.{name}: expected a nonempty name")
    if "shared_directions" in network and type(network["shared_directions"]) is not bool:
        raise ValueError(f"{field}.shared_directions: expected a Boolean")
    if "interposer_pitch_um" in network:
        _positive(network["interposer_pitch_um"], f"{field}.interposer_pitch_um")
    exchange_inputs(network["topology"], network.get("endpoint_energy_split"), network.get("switch_forwarding"), field)


def _network_link(network, dies, used, group, path):
    topology = network["topology"]
    try:
        required = _minimum_ports(topology, group)
    except ValueError as exc:
        raise ValueError(f"{path}.topology: {exc}") from None
    medium = _sku(network["attachment"], "attachments")
    if "fiber_type" in network:
        fiber_type = medium.get("fiber_type")
        if fiber_type is None or network["fiber_type"] != fiber_type:
            requirement = fiber_type or "no fiber declaration"
            raise ValueError(f"{path}.fiber_type: {network['attachment']} requires {requirement}")
    if isinstance(medium.get("ethernet"), dict) and (
            network.get("shared_directions") or topology == "switch" or
            {"transfer_clock_ghz", "interposer_pitch_um"} & network.keys()):
        raise ValueError(f"{path}: the integrated Ethernet PHY requires dedicated full-duplex port pairs "
                         "with the standard signaling clock")
    if medium.get("ethernet") and (network.get("shared_directions") or "interposer_pitch_um" in network):
        raise ValueError(f"{path}: Ethernet requires separate transmit and receive board lanes")
    host = network["host"]
    if not isinstance(host, str) or host not in dies:
        raise ValueError(f"{path}.host: {host!r} is not a declared die")
    if dies[host]["role"] != "logic":
        raise ValueError(f"{path}.host: {host!r} must be a logic die")
    host_process = process_node(dies[host]["node"], f"{path}.host")
    validate_electrical_process(medium.get("ethernet"), (host_process.name,), f"{path}.attachment")
    lanes = _count(network["lanes"], f"{path}.lanes")
    # Network widths are lane counts and rates (equivalent full-duplex pairs for SerDes).
    # Nominal operating limits are checked separately from routing density.
    rate = _positive(network["lane_gbps"], f"{path}.lane_gbps")
    if rate > medium["gbps_per_lane"]:
        raise ValueError(f"{path}.lane_gbps: {rate:g} Gb/s/lane is unsupported by logic link {network['attachment']}")
    if "reach_mm" in network and "length_mm" in network:
        raise ValueError(f"{path}.length_mm: specify one network route length")
    length_key = "reach_mm" if "reach_mm" in network else "length_mm"
    length, reach = attachment_length(medium, network, path, field=length_key)
    if length < 0 or (reach is not None and length > reach):
        raise ValueError(f"{path}.{length_key}: {length:g} mm exceeds {network['attachment']} reach")
    ports = _count(network["links_per_chip"], f"{path}.links_per_chip")
    if ports < required:
        raise ValueError(f"{path}.links_per_chip: {topology} over {group} peers requires {required} ports per chip, got {ports}")
    if isinstance(medium.get("ethernet"), dict) and topology == "fully_connected" and required and ports % required:
        raise ValueError(f"{path}.links_per_chip: {ports} Ethernet ports per chip must split evenly across "
                         f"the {required} peers in a fully connected fabric")
    bw = _port_rate(lanes, rate)
    _port_geometry(used, medium, host, bw, ports, network["attachment"], lanes=lanes)
    link = _link(medium, bw, length, lanes, nodes=(dies[host]["node"],), technology=_offdie_wiring(host_process),
                 path=path)
    if "transfer_clock_ghz" in network:
        link["transfer_clock_ghz"] = _positive(network["transfer_clock_ghz"], f"{path}.transfer_clock_ghz")
    with_network_energy(link, network, path)
    if "shared_directions" in network:
        link["shared_directions"] = network["shared_directions"]
    if network.get("source"):
        link["source"] += f" Configuration: {network['source']}"
    if medium.get("derive", {}).get("kind") == "interposer_25d":
        link["timing_unknown"] = (*link.get("timing_unknown", ()), "phy_clock_handoff")
        record_clock_boundary(link, "phy_clock_handoff")
    area = apply_endpoint_characterization(link, network, path, allow_area=True,
                                           flight_ns=length / propagation_velocity(medium), host_node=host_process.name)
    if medium.get("derive", {}).get("kind") == "interposer_25d":
        # Endpoint budgets of package and board networks stay with the network transport model.
        charge_local_link_estimates(link, medium.get("catalog_key", f"attachments.{network['attachment']}"),
                                    corner=None, clock_ghz=medium["derive"].get("clock_ghz", rate) / 2,
                                    stages=LOCAL_HANDOFF_STAGES)
    if area is not None:
        used[host]["additional_phy_mm2"] += ports * area
    return link, {"topology": network["topology"], "links_per_chip": ports,
                  **{key: network[key] for key in ("endpoint_energy_split", "switch_forwarding") if key in network}}


def _assemble_network(system, dies, used, timing=None):
    _keys(system, ["packages", "chips_per_package"], _SYSTEM_FIELDS)
    packages = _count(system["packages"], "packages")
    ranks = _count(system["chips_per_package"], "hardware.system.chips_per_package")
    system = {key: val for key, val in system.items() if val is not None}
    if set(system) & {"within", "between"} != ({"within"} if ranks > 1 else set()) | (
            {"between"} if packages > 1 else set()):
        raise ValueError("provide system.within for multi-chip packages and system.between for multi-package systems; "
                         "use null to remove an inherited link for a single chip or package")
    attachments = catalog()["attachments"]
    for name in ("within", "between"):
        if name in system:
            network = system[name]
            if not isinstance(network, Mapping):
                raise ValueError(f"hardware.system.{name}: expected a mapping")
            attachment = network.get("attachment")
            allowed = {key for key, medium in attachments.items() if medium.get("network_scope") == name}
            if not isinstance(attachment, str) or attachment not in allowed:
                raise ValueError(f"hardware.system.{name}.attachment: use {' or '.join(sorted(allowed))}")
    names = set(system) & {"within", "between"}
    links = {}
    interconnects = {}
    for name in sorted(names):
        links[f"fabric_{name}"], interconnects[name] = _network_link(
            system[name], dies, used, ranks if name == "within" else packages, f"hardware.system.{name}")
        interconnects[name]["link"] = f"fabric_{name}"
    # For a single network dimension the existing alpha-beta path prices the full topology.
    # Hierarchy has two physical link rates, selected per collective by the hierarchy backend.
    primary = interconnects.get("between", interconnects.get("within", {}))
    return links, {"chips": ranks * packages, "interconnect": primary}, interconnects


def _validate_dies(data):
    dies = _named(data["dies"], "die")
    limits = catalog()["layout"]
    for die in dies.values():
        _keys(die, ["name", "area_mm2", "node", "role"],
              ["count", "edge_fraction", "bond_fraction", "controller_length_mm", "bus_clock_ratio", "source",
               "assumptions", "outline_mm"])
        if _count(die.get("count", limits["dies_per_record"]), "physical die count") != limits["dies_per_record"]:
            raise ValueError(f"{die['name']}: one connected physical die per die record; declare chips_per_package to scale out")
        die["count"] = limits["dies_per_record"]
        process_node(die["node"], f"hardware.dies.{die['name']}.node")
        if not isinstance(die["role"], str) or die["role"] not in {"logic", "io"}:
            raise ValueError(f"hardware.dies.{die['name']}.role: unsupported die role {die['role']!r}")
        die["area_mm2"] = _positive(die["area_mm2"], "physical die area")
        if die.get("outline_mm") is not None:
            from vlsr.bus_edge import checked_outline
            die["outline_mm"] = list(checked_outline(die["outline_mm"], f"hardware.dies.{die['name']}.outline_mm", die["area_mm2"]))
            die["area_mm2"] = die["outline_mm"][0] * die["outline_mm"][1]
        if die.get("controller_length_mm") is not None:
            _positive(die["controller_length_mm"], f"hardware.dies.{die['name']}.controller_length_mm")
    compute = [die for die in dies.values() if die["role"] == "logic"]
    carrier = [die for die in dies.values() if die["role"] == "io"]
    if len(compute) != 1:
        raise ValueError("hardware.dies: a chip requires exactly one compute die; disconnected logic dies need "
                         "an explicit delivery route with its own clock crossing and port budget")
    decl = data.get("carrier_link")
    if (decl is None and carrier) or len(carrier) > 1 or (decl is not None and len(carrier) != 1):
        raise ValueError("a separate I/O carrier needs an explicit route; declare one carrier die and its carrier_link")
    if decl:
        _keys(decl, ["host", "attachment", "window_mm2"],
              ["length_mm", "esd", "data_fraction", "source", "assumptions", "endpoint_characterization"])
        if decl["host"] != carrier[0]["name"]:
            raise ValueError("carrier_link.host must name the I/O die connected to the compute die")
    return dies, compute[0], carrier[0] if carrier else None


def _check_processes(data, dies, compute, carrier):
    """Stop before characterization if the selected physical components cannot compose."""
    from vlsr.backends import openram

    compute_process = process_node(compute["node"], f"hardware.dies.{compute['name']}.node")
    for tier in _named(data["tiers"], "memory level").values():
        field = f"hardware.tiers.{tier['name']}"
        if not isinstance(tier.get("host"), str) or tier["host"] not in dies:
            raise ValueError(f"{field}.host: give a declared die name")
        if tier.get("kind") == "cache":
            continue  # Tagged array qualification is checked by the cache compiler.
        _tier_fields(tier)
        die = dies[tier["host"]]
        if not isinstance(tier["technology"], str) or not isinstance(tier["attachment"], str):
            raise ValueError(f"{field}: technology and attachment must be names")
        sku = _sku(tier["technology"], "memory")
        medium = _sku(tier["attachment"], "attachments")
        storage = _tier_process(tier, sku, medium, die)
        if storage:
            from vlsr.techpack import active as active_techpack

            carried_sram = active_techpack().sram_technology
            tech = carried_sram["openram"] if carried_sram else storage.require("openram_technology", f"{field}.node")
            if not openram.available(tech):
                raise ValueError(f"{field}.node: {storage.name} has no qualified OpenRAM {tech} macro table")
            if storage.name != die["node"]:
                raise ValueError(f"{field}.attachment: no characterized {storage.name} to {die['node']} "
                                 f"endpoint pair for {tier['attachment']}")
    if carrier and compute_process.name != carrier["node"]:
        raise ValueError(f"hardware.carrier_link.attachment: no characterized {compute_process.name} to "
                         f"{carrier['node']} endpoint pair for {data['carrier_link']['attachment']}")
    for die in dies.values():
        process_node(die["node"], f"hardware.dies.{die['name']}.node").require(
            "wiring_technology", f"hardware.dies.{die['name']}.node")
    return compute_process


def _controller_crossing_asserted(assertions, tier):
    prefix = f"memory.{tier}.controller_pipeline.clock_crossing."
    return assertions is not None and any(path.startswith(prefix) for path in assertions.entries)


def _wide_io_tier(tier, medium):
    """Rewrite a stacked tier's pin width, rate and bandwidth from its footprint (vlsr.wide_io)."""
    from vlsr.wide_io import wide_io_rates

    field = f"hardware.tiers.{tier['name']}.wide_io"
    if medium.get("kind") not in STACKED_KINDS or "rates" not in tier or "device_outline_mm" not in tier:
        raise ValueError(f"{field}: needs a stacked (microbump_3d or hybrid_bond_3d) rated tier with device_outline_mm")
    pitch = medium.get("pitch_um") or (medium.get("derive") or {}).get("pitch_um")
    if not pitch:
        raise ValueError(f"{field}: the attachment states no bump pitch")
    w = wide_io_rates(tier["device_outline_mm"], float(pitch), tier["wide_io"], field)
    rates = dict(tier["rates"])
    rates.update(data_io_bits=w["data_io_bits"], device_io_bits=w["data_io_bits"], lane_rate_gbps=w["lane_rate_gbps"],
                 bandwidth=w["bandwidth_bytes_per_s"])
    rates["assumptions"] = {**rates.get("assumptions", {}), "wide_io": w["statement"],
                            **{f"wide_io.{k}": v for k, v in (tier["wide_io"].get("assumptions") or {}).items()}}
    for key in ("data_io_bits", "device_io_bits", "lane_rate_gbps", "bandwidth"):
        rates["assumptions"].pop(key, None)
    if (lane := tier["wide_io"].get("lane_standby")) is not None:
        if (not isinstance(lane, Mapping) or set(lane) != {"w_per_added_dq", "source"}
                or not isinstance(lane["source"], str) or not lane["source"].strip()
                or type(lane["w_per_added_dq"]) not in (int, float) or not lane["w_per_added_dq"] >= 0):
            raise ValueError(f"{field}.lane_standby: give {{w_per_added_dq: W >= 0, source: ...}}")
        reference = int(tier["rates"]["device_io_bits"])
        if w["data_io_bits"] < reference:
            raise ValueError(f"{field}.lane_standby: the widened interface is narrower than the declared one")
        rates["wide_io_standby"] = {"reference_io_bits": reference, "w_per_added_dq": float(lane["w_per_added_dq"]),
                                    "source": lane["source"]}
        rates["assumptions"]["wide_io.lane_standby"] = (
            f"Standby of the declared {reference}-DQ interface plus {lane['w_per_added_dq'] * 1e3:g} mW per added DQ: "
            f"{lane['source']}")
    return {**tier, "rates": rates, "wide_io_detail": {k: v for k, v in w.items() if k != "statement"}}


STACKED_KINDS = ("microbump_3d", "hybrid_bond_3d")


def _stacked_delivery(host, levels, topology, banks):
    """Geometric bank routes when every off-die level this die serves is a stack bonded on top of it."""
    from vlsr.stacked_delivery import stacked_route

    tiers = [topology[m["name"]] for m in levels]
    if not tiers or any(t["host"] != host["name"] or "device_outline_mm" not in t
                        or _sku(t["attachment"], "attachments").get("kind") not in STACKED_KINDS for t in tiers):
        return None
    if len(tiers) > 1:
        return None                                    # one stacked tier per die in the compact model
    tier = tiers[0]
    gap = catalog()["layout"]["interposer_device_clearance_mm"]
    return stacked_route(host["area_mm2"], banks, tier["device_outline_mm"], tier["instances"], gap,
                         mapping=tier.get("bank_mapping", "interleaved"))


def _add_delivery(data, die, carrier, levels, topology, links, used, profile, timing=None, placed=None,
                  assertions=None):
    from vlsr.fabric_routes import controller_route

    process = process_node(die["node"], f"hardware.dies.{die['name']}.node")
    shared_clock = clock_mode(data) == "shared" or process.wiring_technology != td.SILICON_TECH
    for mem in levels:
        stages = mem.get("staged_through", ())
        for stage in stages:
            detail = topology.get(stage)
            if detail and (detail["host"] != die["name"] or detail["attachment"] != "on_die"):
                raise ValueError(f"{mem['name']}: staging buffer {stage!r} must be in compute-local SRAM; "
                                 "carrier staging requires directional link routing")
    peak = max(profile["ingress"]["peak_bytes_per_s"].values())
    clock = routing_clock(profile)
    nonlocal_levels = [mem for mem in levels if topology[mem["name"]]["attachment"] != "on_die"
                       or topology[mem["name"]]["host"] != die["name"]]
    if not nonlocal_levels:
        return placed[0] if placed else {}, {}

    def route(host, tier=None):
        if placed is not None:
            routes, tier_routes = placed
            name = tier_routes[tier] if tier is not None else f"{host['name']}_controller_to_bank"
            detail = routes[name]
            return detail["link"], detail
        name = f"{host['name']}_controller_to_bank"
        node = process_node(host["node"], f"hardware.dies.{host['name']}.node")
        stacked = None if "controller_length_mm" in host else _stacked_delivery(host, nonlocal_levels, topology,
                                                                                  profile["array_count"])
        section = _bus_cross_section(stacked, host, topology.values())
        link, detail = controller_route(name, section.pop("area_mm2", host["area_mm2"]), profile["array_count"], clock, peak,
                                        route_length_mm=(stacked["route_length_mm"] if stacked
                                                         else host.get("controller_length_mm")),
                                        technology=node.wiring_technology, side_mm=(host.get("outline_mm") or [None])[0], **section)
        if section.get("cross_section") == "asap7_m9" and node_scaling_at() == 5:
            link["assumptions"] = {**link["assumptions"], "bus_cross_section": "Borrowed: tracks at the die's edge are ASAP7's M9 and M8 at 0.32 um, on a 5 nm die. No 5 nm wire was simulated here; "
                                   "delay is the 45 nm track plan's and energy the node table's step from ASAP7's bus."}
            detail = {**detail, "assumptions": link["assumptions"]}
        if stacked:
            link["assumptions"] = {**link["assumptions"], **stacked["assumptions"]}
            detail = {**detail, "assumptions": link["assumptions"],
                      "stacked_delivery": {k: v for k, v in stacked.items() if k != "assumptions"}}
        if timing:
            link.update(transfer_clock_ghz=clock, transfer_stripes=profile["array_count"])
        if (parts := circuit_parts()) and parts.part("bus") and not stacked:
            link, detail = parts.bus_link(link, detail, clock)
        elif host.get("bus_clock_ratio", 1) != 1:
            from vlsr.accuracy import choice
            from vlsr.bus_clock import option
            bus = option(host["bus_clock_ratio"], choice("bus_repeaters"))
            link["bus_clock"] = bus
            detail = {**detail, "capacity_bytes_per_s": detail["capacity_bytes_per_s"] * bus["ratio"],
                      "routing_capacity_bytes_per_s": detail["routing_capacity_bytes_per_s"] * bus["ratio"],
                      "lane_rate_gbps": detail["lane_rate_gbps"] * bus["ratio"],
                      "energy_pj_per_bit": detail["energy_pj_per_bit"] * bus["energy_factor"], "bus_clock": bus}
        links[name] = link
        if parts and not parts.part("bus"):
            parts.bus_link(link, detail, clock)
        from vlsr import node_scaling
        if (scaling := node_scaling.active()) is not None:
            # Repeater, receiver and register cells scale as logic; the 45 nm track plan is kept (labelled).
            detail = {**detail, "area_mm2": detail["area_mm2"] * scaling.f("logic_area")}
        used[host["name"]]["controller_route_mm2"] = detail["area_mm2"]
        return name, {**detail, "link": name}

    if placed is None or carrier:
        compute_name, compute_route = route(die)
    else:
        compute_name, compute_route = None, None
    delivery = {die["name"]: compute_route} if placed is None else placed[0]
    carrier_path = []
    carrier_detail = {}
    if carrier:
        if placed is None:
            carrier_name, carrier_route = route(carrier)
            delivery[carrier["name"]] = carrier_route
        else:
            carrier_name, carrier_route = None, {"capacity_bytes_per_s": peak}
        decl = data["carrier_link"]
        medium = _carrier_medium(decl, _sku(decl["attachment"], "attachments"))
        if medium["kind"] != "hybrid_bond_3d":
            raise ValueError("carrier_link needs a hybrid-bond attachment")
        window = _positive(decl["window_mm2"], "carrier bond window area")
        length, reach = attachment_length(medium, decl, "hardware.carrier_link")
        length = float(length)
        if length < 0 or (reach is not None and length > reach):
            raise ValueError(f"carrier link length {length:g} mm exceeds {decl['attachment']} reach")
        pitch_mm, fraction = _bond_geometry(medium)
        parts = circuit_parts()
        if parts and parts.part("bond"):
            pitch_mm, medium = parts.bond_medium(pitch_mm, medium)
        path_peak = min(peak, compute_route["capacity_bytes_per_s"], carrier_route["capacity_bytes_per_s"])
        name = "carrier_bond"
        host_process = process_node(die["node"], f"hardware.dies.{die['name']}.node")
        lane_rate = medium["gbps_per_lane"]
        pad_fraction = medium.get("data_fraction", fraction) if "data_fraction_source" in medium else fraction
        if "esd" in decl:
            # Size the protected lane first to bound both rate and landing area.
            bond = _link({**medium, "declared": False}, _port_rate(1, lane_rate), length, 1,
                         technology=_offdie_wiring(host_process))
            lane_rate = min(lane_rate, bond["lane_rate_gbps"] / bond["wires_per_bit"])
            pad_fraction *= min(1.0, (pitch_mm * 1000) ** 2 / bond["lane_area_um2"])
        fitted = parallel_payload_capacity(medium, math.floor(window * pad_fraction / pitch_mm**2))
        lanes = min(_port_count(path_peak, lane_rate), fitted)
        if lanes < 1:
            raise ValueError(f"carrier bond window of {window:g} mm² cannot fit one payload lane")
        rate = _port_rate(lanes, lane_rate)
        if medium.get("declared"):
            rate = min(rate, path_peak)
        if "esd" in decl:
            links[name] = {**bond, "lanes": lanes, "lane_rate_gbps": rate * BITS_PER_BYTE / (lanes * HZ_PER_GHZ)
                           * bond["wires_per_bit"]}
        else:
            links[name] = _link(medium, rate, length, lanes, technology=_offdie_wiring(host_process))
        if parts:
            parts.bond_link(links[name], lanes, pitch_mm)
        if timing:
            bond = links[name]
            apply_phy_timing(bond, medium, length, corner=timing)
            missing = tuple(stage for stage in bond.get("timing_unknown", ()) if stage != "phy_clock_handoff")
            bond["timing_unknown"] = (*missing, "carrier_link_clock_handoff")
            record_clock_boundary(bond, "carrier_link_clock_handoff")
        apply_endpoint_characterization(links[name], decl, "hardware.carrier_link",
                                        flight_ns=length / propagation_velocity(medium))
        if timing:
            charge_local_link_estimates(links[name], medium.get("catalog_key", f"attachments.{decl['attachment']}"),
                                        corner=timing, clock_ghz=clock, medium=medium)
        apply_lane_standby_default(links[name], medium, explicit=bool(
            assertions and f"links.{name}.leakage_w_per_lane" in assertions.entries))
        for host in (die, carrier):
            _port_geometry(used, {**medium, "data_fraction": pad_fraction, "pitch_um": pitch_mm * 1000,
                                       "pad_geometry": None},
                           host["name"], rate, 1, name, lanes=lanes, overlap=window)
        if "esd" in decl:
            carrier_esd = {"esd": dict(decl["esd"]), "energy_pj_per_bit": links[name]["energy_pj_per_bit"],
                           "statement": links[name]["assumptions"].get("silicon.esd", "no ESD capacitance (model none)")}
        carrier_path = [link for link in (carrier_name, name) if link is not None]
        carrier_detail = {"source": decl.get("source", medium["source"]), "window_mm2": window,
                          **({"attachment": decl["attachment"]} if medium.get("declared") else {}),
                          "from": carrier["name"], "to": die["name"],
                          "active_lanes": lanes, "capacity_bytes_per_s": rate, "route_mm": length,
                          "pitch_um": pitch_mm * 1000,
                          "used_pad_area_mm2": parallel_signals(medium, lanes)["signal_lanes"] * pitch_mm**2 / pad_fraction,

                          **({"data_fraction": medium["data_fraction"], "data_fraction_source": medium["data_fraction_source"]}
                             if "data_fraction_source" in medium else {}),
                          **({"esd": carrier_esd} if "esd" in decl else {})}

    for mem in nonlocal_levels:
        detail = topology[mem["name"]]
        dram = mem.get("dram_timing")
        controller_device = dram or detail.get("controller_device")
        controller_fifo = shared_clock or _controller_crossing_asserted(assertions, mem["name"])
        port = [mem["link"]] if mem.get("link") else []
        carrier_attached = detail["host"] != die["name"]
        carrier_local = bool(placed is not None and carrier_attached and detail["attachment"] == "on_die")
        upstream = ["carrier_bond"] if carrier_local else carrier_path if carrier_attached else []
        bank_name, bank_route = compute_name, compute_route
        on_carrier = carrier_name if carrier_attached else None
        if placed is not None:
            if carrier_attached and not carrier_local:
                on_carrier, carrier_route = route(carrier, mem["name"])
                upstream = ([on_carrier] if on_carrier else []) + upstream
            elif not carrier_attached:
                bank_name, bank_route = route(die, mem["name"])
        mem["link"] = port + upstream + ([bank_name] if bank_name else [])
        if controller_device or (timing and detail["bank_regions"] is not None):
            mem.setdefault("request_path", list(reversed(mem["link"])))
            if "controller_pipeline" not in mem:
                if controller_device:
                    pipe, _, estimate = timed_controller_pipeline(
                        controller_device, timing or "compact", host_clock_ghz=clock,
                        device_links=len(port), interface=detail.get("memory_interface"), installed=True,
                        shared_clock=controller_fifo,
                    )
                    if dram is None:
                        pipe["controller_burst_bytes"] = controller_device["organization"]["burst_bytes"]
                        # The idealized study specifies its installed device rate. Size the digital
                        # word path to carry that interface and reserve the replicated circuit cost.
                        total_bursts = controller_device["instances"] * controller_device["organization"]["pseudochannels_per_instance"]
                        words = math.ceil(mem["bandwidth_bytes_per_s"] /
                                          (total_bursts * pipe["controller_burst_bytes"] * pipe["clock_ghz"] * HZ_PER_GHZ))
                        if words > 1:
                            for field in ("burst_port_bits", "area_mm2", "standby_w"):
                                pipe[field] *= words
                            pipe["activity_pj_per_burst"] = {
                                direction: value * words for direction, value in pipe["activity_pj_per_burst"].items()}
                            for field in ("slices_per_instance", "leakage_w_per_instance"):
                                estimate[field] *= words
                            estimate["default_basis"] += " The ideal device declaration reserves parallel word ports."
                    if estimate:
                        detail["controller_characterization"] = estimate
                        if basis := estimate.get("default_basis"):
                            for field in ("area_mm2", "standby_w", "activity_pj_per_burst", "burst_port_bits"):
                                if field in pipe:
                                    mem["assumptions"][f"controller_pipeline.{field}"] = f"Default assumption. {basis}"
                        if basis := controller_device.get("array_default_basis"):
                            for field in ("organization.bank_groups", "organization.banks_per_pseudochannel", "timings_ns"):
                                mem["assumptions"][f"dram_timing.{field}"] = f"Default assumption. {basis}"
                else:
                    macro = detail.get("sram_macro")
                    pipe = controller_pipeline(
                        timing or "compact", macro["clock_ghz"] if macro else td.SRAM_CLOCK_GHZ,
                        host_clock_ghz=clock, device_links=len(port), dram=False, shared_clock=shared_clock,
                    )
                slice_kind = next((t.get("controller_slice") for t in data["tiers"] if t["name"] == mem["name"]), None)
                if controller_device and slice_kind not in (None, "litedram_1x"):
                    from vlsr.hbm_knobs import widen_controller_slice
                    pipe, statement = widen_controller_slice(pipe, slice_kind,
                                                             f"hardware.tiers.{mem['name']}.controller_slice")
                    mem["assumptions"]["controller_pipeline.controller_slice"] = statement
                mem["controller_pipeline"] = pipe
            else:
                pins = detail.get("memory_interface", {}).get("hbm3_pins", {})
                if "installed_timing" in pins:
                    mem["controller_pipeline"] = {**hbm3_read_pin_fields(pins), **mem["controller_pipeline"]}
            detail["request_path"] = mem["request_path"]
            detail["controller_pipeline"] = mem["controller_pipeline"]
            controller_area = (mem["controller_pipeline"] or {}).get("area_mm2")
            if type(controller_area) in (int, float) and 0 < controller_area < math.inf:
                used[detail["host"]]["controller_core_mm2"] = (
                    used[detail["host"]].get("controller_core_mm2", float()) + controller_area)
        if carrier_attached:
            detail["bond_area_mm2_per_host"] = carrier_detail["used_pad_area_mm2"]
            detail["pad_area_mm2_per_stack"] = carrier_detail["used_pad_area_mm2"]
        detail["delivery"] = ("SRAM root → hybrid bond → compute wire → bank" if carrier_local else
                              "carrier wire → hybrid bond → compute wire → bank" if carrier_attached else
                              "controller wire → bank")
        delivery_rates = (
            [bank_route["capacity_bytes_per_s"]] +
            ([detail.get("controller_path_bytes_per_s", peak), carrier_detail["capacity_bytes_per_s"]]
             if carrier_local else [carrier_route["capacity_bytes_per_s"], carrier_detail["capacity_bytes_per_s"]]
             if carrier_attached else []))
        detail["controller_path_bytes_per_s"] = None if None in delivery_rates else min(delivery_rates)
        pipeline, requested = mem.get("controller_pipeline"), mem.get("request_path")
        if (controller_device and isinstance(pipeline, dict)
                and type(pipeline.get("request_bytes")) is int and pipeline["request_bytes"] > 0
                and isinstance(requested, (list, tuple))):
            command_bytes = pipeline["request_bytes"]
            burst_bytes = controller_device["organization"]["burst_bytes"]
            paths = [(bank_name, bank_route)]
            if carrier_attached:
                paths.append(("carrier_bond", carrier_detail))
                if not carrier_local:
                    paths.append((on_carrier, carrier_route))
            if any(name in requested for name, _ in paths):
                detail["controller_command_bytes_per_burst"] = command_bytes
                detail["controller_path_bytes_per_s"] = min(
                    min(route["capacity_bytes_per_s"],
                        (route.get("routing_capacity_bytes_per_s") or route["capacity_bytes_per_s"]) /
                        (1 + requested.count(name) * command_bytes / burst_bytes))
                    if name in requested else route["capacity_bytes_per_s"]
                    for name, route in paths
                )
    if placed is not None:
        delivery = {row["host"] if sum(other["host"] == row["host"] for other in delivery.values()) == 1
                    else name: row for name, row in delivery.items()}
    return delivery, carrier_detail


def _bandwidth_report(hw, topology, profile, classes):
    from vlsr.mixed_hardware import rate_stream_ceiling

    peak = profile["ingress"]["peak_bytes_per_s"]
    clocks = hw.meta.get("_clock_domains", {})
    logic_report = hw.meta["fabric"]["logic"]
    matrix_name = profile["compute"][0]["name"]
    if (matrix_clock := clocks.get(f"compute:{matrix_name}")) is not None:
        previous = profile["compute"][0]["freq_ghz"]
        factor = matrix_clock.ghz / previous
        peak = {fmt: rate * factor for fmt, rate in peak.items()}
        ingress = {**profile["ingress"], "peak_bytes_per_s": peak}
        if "per_array_bytes_per_s" in ingress:
            ingress["per_array_bytes_per_s"] = {
                fmt: rate * factor for fmt, rate in ingress["per_array_bytes_per_s"].items()}
        logic_report["ingress"] = ingress
        logic_report["peak_macs_per_s"] = {
            fmt: rate * factor for fmt, rate in profile["peak_macs_per_s"].items()}
        if matrix := profile.get("matrix"):
            logic_report["matrix"] = {**matrix, "domain": matrix_clock.domain, "clock_ghz": matrix_clock.ghz}
    if (bank := profile.get("vector")) and (vector_clock := clocks.get(f"compute:{bank['unit']}")):
        ratio = vector_clock.ghz / bank["clock_ghz"]
        logic_report["vector"] = {
            **bank, "domain": vector_clock.domain, "clock_ghz": vector_clock.ghz,
            "operations_per_s_per_rank": {op: rate * ratio for op, rate in bank["operations_per_s_per_rank"].items()},
        }
    exp = profile.get("exponential_issue")
    if exp and (vector_clock := clocks.get(f"compute:{exp['unit']}")) is not None:
        exp["operations_per_s_per_rank"] *= vector_clock.ghz / exp["clock_ghz"]
        exp["clock_ghz"] = vector_clock.ghz
    port = _preferred_weight_port(peak)
    memory = {level.name: level for level in hw.memory}
    for name, detail in topology.items():
        level = memory[name]
        detail["latency_ns"] = level.latency_ns
        if (pipe := detail.get("controller_pipeline")) and (clock := clocks.get(f"controller:{name}")):
            if pipe["clock_ghz"] != clock.ghz:
                detail["controller_pipeline"] = level.controller_pipeline
        attachment_name = f"{name}_attachment"
        attachment = hw.links.get(attachment_name)
        gaps = [topology[stage] for stage in level.staged_through or () if topology[stage].get("sram_gap")]
        gap_rates = [gap["sram_gap_port_bytes_per_s"] / (1 + read_traffic) for gap in gaps
                     if (read_traffic := gap["sram_gap_bytes_per_read_byte"]) is not None]
        gap_unresolved = len(gap_rates) != len(gaps) or (
            detail.get("sram_gap") and detail["sram_gap_bytes_per_read_byte"] is None)
        # Traffic to a reserved staging tier writes and reads at the shared SRAM port.
        stages = [memory[stage].bandwidth_bytes_per_s / 2 for stage in (level.staged_through or ())]
        device = dram_bandwidth(level) if level.dram_timing else None
        if device is not None:
            detail["dram_timing"] = device
            detail["controller_stripe_bytes"] = level.channel_interleave_bytes
        if controller := detail.get("controller_characterization"):
            host = next(die for die in hw.meta["fabric"]["dies"] if die["name"] == detail["host"])
            controller_power(hw, level, controller, device, host_area_mm2=host["area_mm2"],
                             declared_device=detail.get("controller_device"))
        if hw.meta.get("rate_inputs"):
            device_stream = rate_stream_ceiling(level, device)
            stages = [rate_stream_ceiling(memory[stage], None, staged=True) for stage in level.staged_through or ()]
        else:
            device_stream = (level.bandwidth_bytes_per_s * level.stream_efficiency if device is None
                             else device["effective_bytes_per_s"])
        tagged_hit_rate = None
        if level.kind == "cache" and level.cache_array:
            line = level.access_granularity_bytes
            tagged_hit_rate = line / (level.cache_array["lookup_service_s"] + line / device_stream)
            arrays = level.cache["banks"] * level.cache["slices"]
            device_stream = (tagged_hit_rate / arrays
                             if level.cache.get("port_schedule", "single_bank_bound") == "single_bank_bound"
                             else tagged_hit_rate)
        rates = {"device stream": device_stream,
                 "external attachment": attachment.bandwidth_bytes_per_s if attachment else None,
                 "bank delivery": detail.get("controller_path_bytes_per_s"),
                 "staging read and write": min(stages + gap_rates)
                 if stages and len(gap_rates) == len(gaps) else None,
                 "weight register intake": port if (level.kind == "cache" or name not in classes
                                                   or "weight" in classes[name]) else None}
        if tagged_hit_rate is not None:
            rates["serial tag and data hit"] = rates.pop("device stream")
        handoff = {}
        if clocks:
            from vlsr.clock_domains import read_handoff_rates

            handoff = read_handoff_rates(hw, level, matrix_name)
            if handoff:
                rates["clock handoff"] = handoff["effective_bytes_per_s"]
            path = (level.link,) if isinstance(level.link, str) else (level.link or ())
            ports = [hw.links[link].bandwidth_bytes_per_s for link in path if hw.links[link].bandwidth_bytes_per_s]
            if ports and rates["bank delivery"] is not None:
                rates["bank delivery"] = min(*ports, rates["bank delivery"])
        active_rates = {key: value for key, value in rates.items() if value is not None}
        binding = min(active_rates, key=lambda key: (active_rates[key], key != "weight register intake"))
        effective_rate = None if gap_unresolved else active_rates[binding]
        if gap_unresolved:
            binding = "SRAM request width unresolved"
        scope = "weight delivery ceiling, all eligible banks occupied" if rates["weight register intake"] is not None else "tier delivery ceiling; weight placement is ineligible"
        if clocks and rates["weight register intake"] is not None:
            other = {key: value for key, value in active_rates.items() if key != "weight register intake"}
            hw.meta["fabric"].setdefault("bandwidth_paths", {})[name] = {
                "supplied_bytes_per_s": level.bandwidth_bytes_per_s,
                "logic_intake_bytes_per_s": rates["weight register intake"],
                "effective_bytes_per_s": effective_rate,
                "binding": "logic_intake" if binding == "weight register intake" else binding,
                "other_limits_bytes_per_s": other,
            }
        detail["bandwidth"] = {"device_peak_bytes_per_s": level.bandwidth_bytes_per_s,
            "device_stream_bytes_per_s": device_stream, "attachment_bytes_per_s": rates["external attachment"],
            "controller_path_bytes_per_s": rates["bank delivery"], "staging_bytes_per_s": rates["staging read and write"],
            "weight_port_bytes_per_s": rates["weight register intake"], "effective_weight_bytes_per_s": effective_rate,
            "binding": binding, "scope": scope, "weight_ports_by_format_bytes_per_s": peak,
            **({"clock_handoff_bytes_per_s": rates["clock handoff"], "clock_handoff": handoff} if handoff else {}),
            "supply_exceeds_weight_ports": (rates["weight register intake"] is not None
                                           and device_stream > rates["weight register intake"])}
        if tagged_hit_rate is not None:
            detail["bandwidth"].update(installed_data_bytes_per_s=level.bandwidth_bytes_per_s,
                                       installed_tag_and_data_hit_bytes_per_s=tagged_hit_rate)
            detail["bandwidth"]["scope"] = "Hit delivery through the tagged tier for eligible backing weights."


def _register_read_window(hw, level, detail, amount, count, granule, round_trip_s):
    """Install a bounded register window, with separately priced command and data state."""
    from vlsr.fabric_routes import _characterize, _controller_policy
    from vlsr.mappers.base import link_path
    from vlsr.process_wires import endpoint_area, routing_stack

    die = next(d for d in hw.meta["fabric"]["dies"] if d["name"] == detail["host"])
    technology = process_node(die["node"], f"hardware.dies.{die['name']}.node").wiring_technology
    layer = _controller_policy(technology)["layer"]
    pitch_mm = routing_stack(technology).layer(layer).pitch_um / 1000
    clock = min(unit.freq_ghz for unit in hw.compute)
    lane, circuit = _characterize(technology, pitch_mm, clock, layer)
    command = (level.controller_pipeline or {}).get(
        "request_bytes", timing_profiles()["controller"]["command_flit_bits"] // BITS_PER_BYTE)
    overhead = (granule + command) / granule
    payload_bits = int(amount * BITS_PER_BYTE)
    installed_bits = int(count * (granule + command) * BITS_PER_BYTE)
    area = installed_bits * (circuit.cell_area_um2 + endpoint_area(technology)) / 1e6
    budget = die["placement_budget"]
    if area + budget["die_used_mm2"] > die["area_mm2"]:
        raise ValueError(f"hardware.tiers.{level.name}: too little die area for {amount:g} B of "
                         "controller register storage; provide a qualified memory buffer")
    budget["die_used_mm2"] += area
    budget["controller_route_mm2"] += area
    name = f"{level.name}_controller_window"
    hw.links[name] = replace(
        lane, name=name, lanes=payload_bits, leakage_w_per_lane=lane.leakage_w_per_lane * overhead,
        lane_rate_gbps=min(lane.lane_rate_gbps, BITS_PER_BYTE * amount / round_trip_s / HZ_PER_GHZ / payload_bits),
        switching_pj_per_toggle=lane.switching_pj_per_toggle * overhead,
        energy_pj_per_bit=lane.switching_pj_per_toggle * lane.activity * overhead,
        fixed_pj_per_bit=float(),
        source=f"Register window using priced launch/capture storage and clock. {lane.source}")
    idle = lane.fixed_pj_per_bit * lane.lane_rate_gbps * installed_bits / 1000
    hw.meta.setdefault("controller_clock_power_w", {})[name] = idle
    links = link_path(level)
    hw.memory[hw.memory.index(level)] = replace(level, link=(*links[:-1], name, links[-1]))
    unbuffered_rate = detail["controller_path_bytes_per_s"]
    detail["controller_path_bytes_per_s"] = min(unbuffered_rate,
                                                hw.links[name].bandwidth_bytes_per_s)
    return {"buffer_link": name, "installed_bits": installed_bits, "area_mm2": area,
            "clock_power_w": idle, "clock_ghz": clock,
            "service_bytes_per_s": hw.links[name].bandwidth_bytes_per_s,
            "unbuffered_controller_path_bytes_per_s": unbuffered_rate}



def _price_registered_delivery_clocks(hw):
    """Charge powered delivery clocks once per installed lane, including idle time."""
    for name, lane in hw.links.items():
        if not lane.lanes or not lane.fixed_pj_per_bit or "clock_slots_per_span" not in (lane.derived_from or {}):
            continue
        clock_w = lane.fixed_pj_per_bit * lane.lane_rate_gbps * lane.lanes / 1000
        hw.meta.setdefault("controller_clock_power_w", {})[name] = clock_w
        hw.links[name] = replace(
            lane, fixed_pj_per_bit=float(),
            energy_pj_per_bit=lane.activity * lane.switching_pj_per_toggle,
            assumptions={**lane.assumptions,
                         "clock": "Installed delivery clocks are charged as powered idle."})



def read_window_paths(hw, level, access, *, initial_state=True):
    """Probe installed read-window routes at each reached bank and source."""
    from vlsr.floorplan_traffic import bank_branch, bank_specific
    from vlsr.mappers.base import link_path
    from vlsr.memory_completion import memory_paths

    if not bank_specific(hw):
        yield from memory_paths(hw, access, initial_state=initial_state)
        return
    groups = hw.meta["floorplan_branches"]
    for slot in range(hw.meta["fabric"]["logic"]["array_count"]):
        channels = {source["pseudochannel_slots"][0] for name in link_path(level) if name in groups
                    for source in bank_branch(groups[name], slot).get("sources", ())}
        for channel in sorted(channels) or (None,):
            yield from memory_paths(hw, access, initial_state=initial_state, bank_slot=slot, probe_channel=channel)


def read_window_requirement(hw, level):
    """Read window at the pin supply and the available path timing."""
    from vlsr.mappers.base import LevelTraffic, link_path
    from vlsr.memory_completion import StageGaps, completion, memory_paths

    granule = level.access_granularity_bytes
    link_delays = [hw.links[name].latency_ns for name in link_path(level)]
    if not granule or any(delay is None for delay in link_delays):
        raise ValueError(f"tier {level.name} needs a stated transfer granule and route delay for read-window sizing")
    fabric = hw.meta.get("fabric", {})
    placed = fabric.get("floorplan", {}).get("bank_specific_completion")
    nominal_s = None
    if level.latency_ns is not None:
        nominal_s = (level.latency_ns + 2 * sum(link_delays)) * NS
        if placed:
            from vlsr.floorplan_traffic import physical_link

            slots = range(fabric["logic"]["array_count"])
            nominal_s = max((level.latency_ns + 2 * sum(link.latency_ns for link in (
                physical_link(hw, name, slot) for name in link_path(level)) if link is not None)) * NS for slot in slots)
    access = {level.name: {"read window": LevelTraffic(read_bytes=granule)}}
    if level.dram_timing is None and level.controller_pipeline is None:
        known_s = None
        missing = {f"memory.{level.name}.{field}" for field in ("controller_pipeline", "device_array_timing")}
    elif placed:
        known_s = float()
        missing = StageGaps()
        for path in read_window_paths(hw, level, access):
            known_s = max(known_s, completion((path,))[0])
            missing.update(path.missing)
            missing.estimated.update(path.estimated)
    else:
        paths = memory_paths(hw, access)
        known_s, _ = completion(paths)
        missing = StageGaps(field for path in paths for field in path.missing)
        missing.estimated.update(field for path in paths for field in path.estimated)
    if nominal_s is None:
        if known_s is None or known_s <= 0 or level.dram_timing is None:
            raise ValueError(f"tier {level.name} needs a device delay or a timed DRAM path for read-window sizing")
        round_trip_s = known_s
    else:
        round_trip_s = nominal_s if known_s is None else max(nominal_s, known_s)
    count = math.ceil(level.bandwidth_bytes_per_s * round_trip_s / granule)
    amount = count * granule
    return amount, granule, count, round_trip_s, known_s, missing


def _provision_read_windows(hw, topology):
    """Reserve enough bytes to cover each installed DRAM port's nominal read round trip."""
    reservations = defaultdict(float)
    from vlsr.mappers.base import link_path

    for index, level in enumerate(hw.memory):
        if level.technology == "sram" or not level.link:
            continue
        detail = topology[level.name]
        host = detail["host"]
        previous = detail.get("read_window", {})
        if link := previous.get("buffer_link"):
            # Measure the span before its own window. The previous circuit's
            # area, clocks and lane service are replaced by the new reservation.
            die = next(item for item in hw.meta["fabric"]["dies"] if item["name"] == host)
            budget = die["placement_budget"]
            budget["die_used_mm2"] -= previous["area_mm2"]
            budget["controller_route_mm2"] -= previous["area_mm2"]
            detail["controller_path_bytes_per_s"] = previous["unbuffered_controller_path_bytes_per_s"]
            level = replace(level, link=tuple(hop for hop in link_path(level) if hop != link))
            hw.memory[index] = level
            hw.links.pop(link)
            hw.meta["controller_clock_power_w"].pop(link)
        queue = next((candidate for candidate in hw.memory if candidate.technology == "sram"
                      and candidate.kind != "cache"
                      and topology[candidate.name]["host"] == host and
                      topology[candidate.name]["attachment"] == "on_die"), None)
        amount, granule, count, round_trip_s, known_s, missing = read_window_requirement(hw, level)
        asserted = hw.meta.get("asserted_read_windows", {}).get(level.name, {})
        if "round_trip_s" in asserted:
            round_trip_s = asserted["round_trip_s"]
            count = math.ceil(level.bandwidth_bytes_per_s * round_trip_s / granule)
        if "slots" in asserted:
            count = asserted["slots"]
        amount = count * granule
        if known_s is None:
            scope = "Rate × round-trip budget, rounded up to prefetch granularity."
        elif level.latency_ns is None:
            scope = "Capacity reservation at installed pin rate using modeled path timing. No runtime throttle."
        else:
            scope = ("Capacity reservation at installed pin rate, using the larger of modeled path timing "
                     "and the device plus round-trip link envelope. No runtime throttle.")
        if queue is not None:
            reservations[queue.name] += amount
            backing = {"buffer_tier": queue.name}
        else:
            clock = min(unit.freq_ghz for unit in hw.compute)
            round_trip_s += 2 * NS / clock
            demand = min(level.bandwidth_bytes_per_s, detail["controller_path_bytes_per_s"])
            count = asserted.get("slots", math.ceil(demand * round_trip_s / granule))
            amount = count * granule
            backing = _register_read_window(hw, level, detail, amount, count, granule, round_trip_s)
            scope = "Register window sized to the installed consumer path, including command state and clock power."
        if level.latency_ns is None:
            scope += " Device service is unresolved."
        detail["read_window"] = {
            **backing, "reserved_bytes": amount,
            "transaction_bytes": granule, "minimum_outstanding_transactions": count,
            "nominal_round_trip_s": round_trip_s,
            "known_read_completion_s": known_s,
            "missing": sorted(missing), "scope": scope,
            **({"estimated": estimated} if (estimated := sorted(getattr(missing, "estimated", set()) - missing))
               else {}),
        }
    for name, amount in reservations.items():
        buffer = next(m for m in hw.memory if m.name == name)
        if amount > buffer.capacity_bytes:
            raise ValueError(f"tier {name} needs {amount:g} B for installed controller read windows; "
                             f"only {buffer.capacity_bytes:g} B installed")
    hw.meta["residency"]["controller_buffer_bytes"] = dict(reservations)


def _preferred_weight_port(peak):
    return peak.get("int8", min(peak.values()))


def _thermal_settings(thermal):
    if not isinstance(thermal, Mapping):
        raise ValueError("thermal must be a mapping of model, limits and policy")
    _keys(thermal, [], ["model", "max_w_per_mm2", "tj_max_c", "ambient_c", "policy", "source", "assumptions", "transient",
                        "fixed_junction_c"])
    if thermal.get("model") not in (None, "w_per_mm2", "hotspot"):
        raise ValueError("thermal.model must be w_per_mm2, hotspot, or null")
    if thermal.get("policy", "throttle") not in ("throttle", "reject", "ignore"):
        raise ValueError("thermal.policy must be throttle, reject, or ignore")
    if not isinstance(thermal.get("source", ""), str):
        raise ValueError("thermal.source must be a string")
    if not isinstance(thermal.get("assumptions", {}), Mapping):
        raise ValueError("thermal.assumptions must be a mapping")
    density = thermal.get("max_w_per_mm2")
    if density is not None and (type(density) not in (int, float) or not 0 < density < math.inf):
        raise ValueError("thermal.max_w_per_mm2 must be a finite positive number")
    ambient = thermal.get("ambient_c")
    if ambient is not None and (type(ambient) not in (int, float)
                                or not -_ZERO_C_K < ambient < math.inf):
        raise ValueError("thermal.ambient_c must be a finite temperature in °C above absolute zero")
    limits = thermal.get("tj_max_c", {})
    if not isinstance(limits, Mapping):
        raise ValueError("thermal.tj_max_c must map die tiers or regions to junction limits in °C")
    for region, limit in limits.items():
        if (not isinstance(region, str) or not region or type(limit) not in (int, float)
                or not -_ZERO_C_K < limit < math.inf):
            raise ValueError(f"thermal.tj_max_c.{region}: give a named die tier or region and a finite limit in °C")
    from vlsr.thermal_transient import settings as transient_settings

    transient_settings(thermal.get("transient"))
    if thermal.get("transient") is not None and thermal.get("model") not in (None, "hotspot"):
        raise ValueError("thermal.transient requires thermal.model hotspot")
    fixed = thermal.get("fixed_junction_c")
    if fixed is not None:
        if type(fixed) not in (int, float) or not -_ZERO_C_K < fixed < math.inf:
            raise ValueError("thermal.fixed_junction_c must be a finite temperature in °C above absolute zero")
        if thermal.get("model") not in (None, "hotspot"):
            raise ValueError("thermal.fixed_junction_c holds the generated HotSpot package at one temperature; "
                             "it requires thermal.model hotspot")
        if thermal.get("transient") is not None:
            raise ValueError("thermal.fixed_junction_c and thermal.transient exclude each other")
    # HotSpot (and its temperature-adjusted static power and joint thermal qualification) is the default
    # thermal model; VLSR_DEFAULT_THERMAL_MODEL=none runs it only when the design states thermal.model.
    from vlsr import backends

    # Joint HotSpot qualification has no clock solve, so an over-limit package is refused. The
    # power-density model keeps the specification policy whether it is stated or defaulted.
    # Fixed-junction (fast) mode uses the generated package model without calling HotSpot, so it stays on it
    # whether or not the HotSpot binary is installed here.
    model = thermal.get("model") or ("hotspot" if thermal.get("fixed_junction_c") is not None
                                     else backends.default_thermal_model())
    if model == "hotspot":
        return {"policy": "reject", **thermal, "model": model}
    return {**thermal, "model": model} if model else dict(thermal)


def compile_fabric(data, *, serving=False, assertions=None, characterization=None):
    """Validate physical devices and routes before emitting an evaluator specification."""
    thermal = data.get("thermal")
    if characterization is not None:
        if thermal is not None and not isinstance(thermal, Mapping):
            raise ValueError("hardware.thermal: expected a mapping")
        if isinstance(thermal, Mapping) and "characterization" in thermal:
            raise ValueError("hardware.thermal.characterization: declare the characterization once")
        data = {**data, "thermal": {**(thermal or {}), "characterization": characterization}}
        thermal = data["thermal"]
    if {"asserted", "unpublished"} & data.keys() or isinstance(thermal, Mapping) and "characterization" in thermal:
        from vlsr.spec import hardware_from_dict

        return hardware_from_dict(data, serving=serving, _assertions=assertions)
    return _compile_fabric_inputs(data, serving=serving, assertions=assertions)


def _compile_fabric_inputs(data, *, serving=False, assertions=None, characterization=None):
    from vlsr.chip_names import normalize_hardware

    data = normalize_hardware(data)
    if "attachments" not in data:
        return _compile_fabric(data, serving=serving, assertions=assertions, characterization=characterization)
    from vlsr.design_attachments import compile_attachments, declared, report

    if not isinstance(data.get("dies"), list):
        raise ValueError("hardware.dies: declare the dies before attachments that derive their links on them")
    _, logic, _ = _validate_dies(deepcopy(data))
    node = process_node(logic["node"], f"hardware.dies.{logic['name']}.node")
    from vlsr.techpack import active as active_techpack

    # A process pack may route off-die attachment lanes on another technology's characterized PHY wires (reported as
    # a carried role); otherwise they use the compute die's own wiring.
    raw_attachments = data["attachments"]
    package_tech = (data.get("package") or {}).get("technology")
    if package_tech is not None:
        from vlsr import package_technology

        if package_technology.current() != package_tech:
            raise ValueError("hardware.package.technology: evaluate the design through vlsr.design "
                             "(evaluate_config / inspect_config), which activates the technology for the whole run")
        raw_attachments = package_technology.apply_to_attachments(raw_attachments, package_tech)
    records = compile_attachments(raw_attachments, active_techpack().attachment_technology
                                  or node.require("wiring_technology", "hardware.dies.node"))
    with declared(records):
        hw = _compile_fabric({key: value for key, value in data.items() if key != "attachments"},
                             serving=serving, assertions=assertions, characterization=characterization)
    hw.meta["fabric"]["attachments"] = report(records)
    return hw


def _record_hbm3_input_gaps(hw):
    level = next((level for level in hw.memory if level.name == "hbm"), None)
    link = hw.links.get("hbm_attachment")
    if level is None or link is None:
        return
    timing = level.dram_timing or {}
    if timing.get("technology") != "hbm3":
        return

    scopes = {}
    if "analog_phy_endpoint" in link.timing_unknown:
        scopes["links.hbm_attachment.analog_phy_endpoint"] = (
            "Installed host PHY launch and capture delays, trained lane skew and jitter. "
            "The HBM3 device pin timing requirements do not specify these installed values.")
    energy = level.dram_timing or level.dram_energy_timing or {}
    if (link.energy_pj_per_bit is None and energy.get("dq_attachment_pj_per_bit") is None
            and not energy.get("dq_energy")):
        scopes["links.hbm_attachment.energy_pj_per_bit"] = (
            "Active transfer energy per DQ bit for the installed attachment with a defined "
            "direction, rail scope and idle baseline.")
    estimated = set()
    if timing.get("device_array_timing_proxy") or timing.get("device_array_timing_budget"):
        scopes["memory.hbm.device_array_timing"] = (
            "Guaranteed internal array timing for the selected stack, speed and operating "
            "conditions. The modeled timings are conditional command budgets.")
        if not timing.get("device_array_timing_proxy"):
            # The command schedule charges the allocated budgets, so timing is estimated rather than open.
            scopes["memory.hbm.device_array_timing"] += " Completion charges these budgets until a qualified device is named."
            estimated.add("memory.hbm.device_array_timing")

    if scopes:
        hw.meta.setdefault("unpublished_inputs", {}).update({
            field: {
                "classification": "not specified by the standard",
                "source": "JEDEC JESD238A",
                "scope": scope,
                "status": "estimated" if field in estimated else "unavailable",
            }
            for field, scope in scopes.items()
        })



def _offdie_wiring(process):
    """Wiring technology of off-die lanes (attachments, package ports, carrier bonds) on a die of ``process``: the
    active process pack may carry them from another characterized technology (reported in its summary)."""
    from vlsr.techpack import active as active_techpack

    return active_techpack().attachment_technology or process.wiring_technology

def _compile_fabric(data, *, serving=False, assertions=None, characterization=None):
    from vlsr.bus_edge import settle
    return settle(lambda: _compile_fabric_once(data, serving=serving, assertions=assertions, characterization=characterization))


def _compile_fabric_once(data, *, serving=False, assertions=None, characterization=None):
    _keys(data, ["format", "name", "logic", "dies", "tiers", "system", "source"],
          ["power_limit_w", "power_limit_scope", "thermal", "cooling", "carrier_link", "classification", "assumptions",
           "proxy_inputs", "timing_pipeline", "floorplan", "fusion_patterns", "_catalog_floorplan_lengths", "clock_domains",
           "power_delivery", "package", "process"])
    if data["format"] != FORMAT:
        raise ValueError(f"unsupported fabric format {data['format']!r}")
    commercial_package = data.get("package", {})
    _keys(commercial_package, [], ["installed_cost", "technology"])
    installed_cost = None
    if "installed_cost" in commercial_package:
        from vlsr.rate_schema import validate_installed_cost

        installed_cost = validate_installed_cost(commercial_package["installed_cost"])
    from vlsr.design import _validate_fabric_sections
    from vlsr.logic import logic_profile

    _validate_fabric_sections(data)
    _keys(data["system"], ["packages", "chips_per_package"], _SYSTEM_FIELDS)
    layered = "network_levels" in data["system"]
    for field in ("collective_policy", "network_attachments", "network_endpoint", "rank_order", "network_trace"):
        if field in data["system"] and not layered:
            raise ValueError(f"hardware.system.{field}: declare system.network_levels with this field")
    if layered:
        from vlsr.network_levels import attachment_profiles, endpoint_profile, rank_order, validate_levels

        normalized_network = validate_levels(data["system"]), attachment_profiles(data["system"])
        endpoint = endpoint_profile(data["system"], assertions)
        placement_order = rank_order(data["system"])
        for field in ("floorplan", "system.wafer_stitch"):
            value = data["system"].get("wafer_stitch") if field.startswith("system.") else data.get(field)
            if value is not None:
                raise ValueError(f"hardware.{field}: named package networks require unplaced, non-wafer endpoints")
    for name in ("within", "between"):
        if data["system"].get(name) is not None:
            _network_fields(data["system"][name], f"hardware.system.{name}")
    authored = data
    data = deepcopy(data)
    timing = data.get("timing_pipeline")
    if timing is not None and (not isinstance(timing, str) or timing not in timing_profiles()["router"]["cycles"]):
        raise ValueError("timing_pipeline must be compact or buffered")
    power_limit = data.get("power_limit_w")
    if power_limit is not None and (type(power_limit) not in (int, float) or not 0 < power_limit < math.inf):
        raise ValueError("power_limit_w must be a finite positive number")
    thermal = _thermal_settings(data.get("thermal", {}))
    proxies = _proxy_inputs(data.get("proxy_inputs", {}))
    if "exponential_issue" in data["logic"]:
        raise ValueError("logic.exponential_issue was replaced by logic.vector_lanes and logic.vector_pipeline_registers; "
                         "remove logic.exponential_issue")
    if "special_function_pipelines" in data["logic"]:
        raise ValueError("logic.special_function_pipelines was replaced by logic.vector_dividers")
    if "gdn_engine" in data["logic"]:
        raise ValueError("logic.gdn_engine (the memory-side gated-delta-rule engine) was removed: VLSR models "
                         "only general accelerator hardware, and the Gated DeltaNet state update runs on the vector "
                         "units; remove logic.gdn_engine")
    matrix_inputs = ("matrix_rows", "matrix_columns", "matrix_energy", "matrix_clock", "matrix_area",
                     "matrix_tile_rows", "matrix_tile_columns", "matrix_tile_latency",
                     "matrix_output_delay", "mac_pipeline_stages",
                     "fold_pipelining", "split_reduction", "weight_load_rows_per_cycle", "weight_load_mode",
                     "partial_sum_unit")
    vector_inputs = ("vector_lanes", "vector_dividers", "vector_pipeline_registers", "vector_arithmetic",
                     "vector_banks_per_array")
    selectors = (*matrix_inputs, *vector_inputs)
    _keys(data["logic"], [], ["profile", "compute", "array_count", "compute_area_budget_mm2", "formats",
                              "source", "assumptions", "unlisted_fast_state_bytes", "vector_circuits", "array_clock_gating", "vector_clock_gating", "array_power_modes", "kernel_concurrency", "memory_power_states", *selectors])
    logic_options = {
        key: data["logic"][key] for key in ("array_count", "compute_area_budget_mm2", "formats", *selectors)
        if key in data["logic"]}
    dies, compute, carrier = _validate_dies(data)
    process = _check_processes(data, dies, compute, carrier)
    power_delivery = None
    if "power_delivery" in data:
        from vlsr.power_delivery import compile_delivery

        power_delivery = compile_delivery(data, dies, assertions)
    rated = "compute" in data["logic"]
    if rated:
        from vlsr.mixed_hardware import rate_logic

        selected = sorted(set(selectors) & logic_options.keys())
        if selected:
            raise ValueError(f"hardware.logic.{selected[0]}: select a characterized logic.profile to configure the mesh or vector bank")
        if assertions:
            adjusted = assertions.overlay({"compute": data["logic"]["compute"]}, only={"compute"}, evidence=True)
            data["logic"]["compute"] = adjusted["compute"]
        profile = rate_logic(data["logic"], compute, independent_clocks=clock_mode(data) == "independent")
    else:
        if "profile" not in data["logic"]:
            raise ValueError("hardware.logic.profile: choose a profile or provide logic.compute rate units")
        if parts := circuit_parts():
            parts.tiers(data, compute, _sku, _sram_bytes)
        profile = logic_profile(data["logic"]["profile"], process=process, **logic_options)
        if parts:
            parts.outline(compute)
        _node_scale_profile(profile)
    configure_profile_clocks(profile, data, technology=process.wiring_technology)
    layout = catalog()["layout"]
    stitch = data["system"].get("wafer_stitch")
    requires_stitch = profile.get("requires_region_routing")
    if "floorplan" in data and (stitch or requires_stitch):
        raise ValueError("hardware.floorplan: omit the floorplan for system.wafer_stitch; use its reticle mesh")
    if requires_stitch and not stitch:
        raise ValueError("wafer-scale hardware requires explicit system.wafer_stitch routing")
    for die in dies.values():
        uses_wafer = stitch is not None and die["role"] == "logic"
        outline_limit = wafer_budget_mm2(die) if uses_wafer else layout_default("reticle_budget_mm2", "mm²")
        if die["area_mm2"] > outline_limit and not die.get("outline_mm"):               # a stated outline was held to the scanner's field
            raise ValueError(f"{die['name']} requests {die['area_mm2']:g} mm², above the {outline_limit:g} mm² "
                             "outline limit for this die class")
    wafer_grid = None
    placement = None
    if "floorplan" in data:
        from vlsr.floorplan import Floorplan
        from vlsr import floorplan_fabric, floorplan_network

        placement = Floorplan(data, dies, compute, carrier, profile, serving=serving)
        # Report the physical assumption for the selected vector estimate.
        # The scalar compatibility view retains its catalog wording.
        for unit in profile["compute"]:
            for key, value in unit["assumptions"].items():
                if isinstance(value, str) and "; replace with " in value:
                    unit["assumptions"][key] = value.split("; replace with ", 1)[0] + "."
        floorplan_network.network_lengths(placement)
        if carrier:
            data["carrier_link"]["length_mm"] = placement.carrier_length()
    if stitch is not None:
        if not requires_stitch or carrier or data["system"]["chips_per_package"] != 1:
            raise ValueError("system.wafer_stitch requires one banked wafer die per package and no carrier")
        from vlsr.wafer import stitch_grid

        wafer_grid = stitch_grid(stitch, compute, layout_default("reticle_budget_mm2", "mm²"))
        arrays = _reticle_inventory(profile["array_count"], wafer_grid, "wafer array count")
        if arrays != profile["array_count"]:
            logic_options.pop("compute_area_budget_mm2", None)
            profile = logic_profile(data["logic"]["profile"], process=process,
                                    **{**logic_options, "array_count": arrays})
            configure_profile_clocks(profile, data, technology=process.wiring_technology)
        compute["area_mm2"] = wafer_grid["active_area_mm2"]
    if assertions and not rated:
        from vlsr.asserted import update_compute_profile

        update_compute_profile(assertions, profile)
        configure_profile_clocks(profile, data, technology=process.wiring_technology)
    if "unlisted_fast_state_bytes" in data["logic"]:
        capacity = data["logic"]["unlisted_fast_state_bytes"]
        if type(capacity) not in (int, float, str) or not 0 <= parse_bytes(capacity) < math.inf:
            raise ValueError("logic.unlisted_fast_state_bytes must be a finite nonnegative byte count")
        size = parse_bytes(capacity)
        profile["unlisted_fast_state_bytes"] = _reticle_inventory(size, wafer_grid, "wafer fast-state bytes") if wafer_grid else size
    if data["logic"].get("source"):
        profile["sources"].append(data["logic"]["source"])
    if data["logic"].get("array_clock_gating"):
        # Opt-in array clock gating (vlsr.array_clock_gating): gate area here, clock energy in the evaluator.
        from vlsr.array_clock_gating import parse as _parse_acg

        _acg = _parse_acg(data["logic"]["array_clock_gating"])
        profile["array_clock_gating"] = dict(_acg)          # read by the evaluator from hw.meta['fabric']['logic']
        profile["logic_area_estimate_mm2"] += int(_acg["gates"]) * float(_acg["area_um2_per_gate"]) * 1e-6
        _mx = next(u for u in profile["compute"] if u.get("kind") != "vector")
        _mx["leakage_w"] = _mx.get("leakage_w", 0.0) + int(_acg["gates"]) * float(_acg.get("leakage_w_per_gate", 0.0))
        profile.setdefault("sources", []).append(f"array_clock_gating: {_acg['source']}")
    if data["logic"].get("vector_clock_gating"):
        # Opt-in clock gating of the vector banks: the same model as the arrays' (vlsr.array_clock_gating),
        # applied to the vector unit's powered-idle clock with its busy time from compute:<vector unit>.
        from vlsr.array_clock_gating import parse as _parse_vcg

        _vcg = _parse_vcg(data["logic"]["vector_clock_gating"])
        profile["vector_clock_gating"] = dict(_vcg)
        profile["logic_area_estimate_mm2"] += int(_vcg["gates"]) * float(_vcg["area_um2_per_gate"]) * 1e-6
        _vu = next(u for u in profile["compute"] if u.get("kind") == "vector")
        _vu["leakage_w"] = _vu.get("leakage_w", 0.0) + int(_vcg["gates"]) * float(_vcg.get("leakage_w_per_gate", 0.0))
        profile.setdefault("sources", []).append(f"vector_clock_gating: {_vcg['source']}")
    if data["logic"].get("memory_power_states"):
        from vlsr.memory_power_states import parse as _parse_mps

        _mps = _parse_mps(data["logic"]["memory_power_states"])
        _mps_level, _mps_tiers = _mps.get("level", "hbm"), [tier["name"] for tier in data["tiers"]]
        if _mps_level not in _mps_tiers:
            raise ValueError(f"logic.memory_power_states.level: no tier named {_mps_level!r} (tiers: {', '.join(_mps_tiers)})")
        profile["memory_power_states"] = dict(_mps)
    if data["logic"].get("kernel_concurrency"):
        # Opt-in concurrent kernels (vlsr.kernel_concurrency): mutual concurrent_with on the listed units.
        from vlsr.kernel_concurrency import parse as _parse_kc

        _kc = _parse_kc(data["logic"]["kernel_concurrency"])
        _names = [_u.get("name") for _u in profile["compute"]]
        if _unknown := [n for n in _kc["units"] if n not in _names]:
            raise ValueError(f"logic.kernel_concurrency.units: no unit named {_unknown[0]!r} (units: {', '.join(_names)})")
        profile["kernel_concurrency"] = dict(_kc)
        for _u in profile["compute"]:
            if _u.get("name") in _kc["units"]:
                _u["concurrent_with"] = [n for n in _kc["units"] if n != _u["name"]]
    if data["logic"].get("array_power_modes"):
        from vlsr.array_power_modes import parse as _parse_apm

        _apm = _parse_apm(data["logic"]["array_power_modes"])
        profile["array_power_modes"] = dict(_apm)
        if not data["logic"].get("array_clock_gating"):
            raise ValueError("logic.array_power_modes needs logic.array_clock_gating")
        profile["logic_area_estimate_mm2"] += profile["compute"][0].get("count", 0) * float(_apm["header_area_um2_per_array"]) * 1e-6
    if data["logic"].get("vector_circuits"):
        # Opt-in Qwen4-derived vector circuits (vlsr.vector_circuits): pipelined divider, port converters.
        from vlsr.vector_circuits import apply as _apply_vector_circuits

        _apply_vector_circuits(profile, data["logic"]["vector_circuits"])
    logic_assumptions = data["logic"].get("assumptions") or {}
    if not isinstance(logic_assumptions, Mapping):
        raise ValueError("hardware.logic.assumptions: expected a mapping of assumption names to values")
    profile["assumptions"].update(logic_assumptions)
    used = defaultdict(lambda: {"edge_ports": [], "bond_windows": [], "on_die_tiers": [],
                                "on_die_mm2": float(), "controller_route_mm2": float(), "phy_landing_mm2": float(),
                                "additional_phy_mm2": float()})
    levels, links, topology, classes, auto_classes = [], {}, {}, {}, {}
    for tier in _named(data["tiers"], "memory level").values():
        controller_fifo = (clock_mode(data) == "shared" or process.wiring_technology != td.SILICON_TECH
                           or _controller_crossing_asserted(assertions, tier["name"]))
        with default_scope(f"memory.{tier['name']}"):
            mem, link, detail = _level(tier, dies, used, timing, profile["compute"][0]["freq_ghz"], wafer_grid, placement,
                                       shared_clock=controller_fifo, assertions=assertions,
                                       sram_characterization=(characterization or {}).get(f"memory:{tier['name']}"))
        levels.append(mem)
        topology[tier["name"]] = detail
        if placement:
            placement.check_tier(tier, detail)
            if detail["bank_regions"]:
                detail["bank_regions"] *= detail["instances"]
                detail["bank_stripe_bytes"] *= detail["instances"]
        if link:
            links[mem["link"]] = link
        if mem.get("kind") == "cache":
            classes[tier["name"]] = []
        elif "classes" in tier:
            classes[tier["name"]] = tier["classes"]
        if "auto_classes" in tier:
            preferred = tier["auto_classes"]
            permitted = set(tier.get("classes", preferred))
            auto_classes[tier["name"]] = [cls for cls in preferred if cls in permitted]
    if not levels:
        raise ValueError("tiers must contain at least one physical memory tier")
    techs = {tier["technology"] for tier in levels}
    if {"stacked_dram", "sedram"} & techs and any(t.startswith("hbm") for t in techs):
        raise ValueError("the reference catalog has no sourced assembly with both separate direct-bonded DRAM and HBM")
    if carrier and not any(detail["host"] == carrier["name"] for detail in topology.values()):
        raise ValueError("a separate I/O carrier must serve at least one configured tier over its carrier_link")

    if layered:
        from vlsr.network_collectives import BACKEND, register
        from vlsr.network_levels import compile_levels, normalized_system

        net_links, levels_network, network_records = compile_levels(
            data["system"], dies, used, normalized=normalized_network)
        register()
        system = normalized_system(data["system"], levels_network, endpoint, placement_order)
        fabric = {}
    else:
        net_links, system, fabric = _assemble_network(data["system"], dies, used, timing)
    links.update(net_links)
    if assertions:
        ethernet_links = {name: link for name, link in net_links.items() if link.get("ethernet")}
        fields = {"energy_pj_per_bit", "activity", "leakage_w_per_lane", "endpoint_bytes_per_s"}
        resolved_links = assertions.overlay({"links": ethernet_links}, only={"links"}, only_fields=fields)["links"]
        for name, link in resolved_links.items():
            circuits = link["link_circuits"]
            optical = circuits["ethernet"] if isinstance(circuits["ethernet"], dict) else None
            characterized = optical if optical is not None else circuits
            for receipt in assertions.receipts.values():
                scope, _, field = receipt["field"].rpartition(".")
                if scope != f"links.{name}" or field not in fields:
                    continue
                # A scoped pilot leaves its quantity unresolved; an assertion may complete it.
                if (field in characterized.get("characterized_inputs", {})
                        and field not in characterized.get("unresolved_reasons", {})):
                    raise ValueError(f"{receipt['field']}: conflicts with endpoint_characterization")
                resolved = {"on_die_intake_bytes_per_s" if field == "endpoint_bytes_per_s" else field}
                startup = characterized.get("characterized_inputs", {}).get("client_dma_latency_ns")
                if field == "endpoint_bytes_per_s" and startup and startup.get("basis") != READY_CLIENT_BRIDGE:
                    resolved.add("mac_client_dma_and_intake")
                    link["timing_unknown"] = tuple(stage for stage in link["timing_unknown"] if stage not in resolved)
                for mapping in ("unresolved", "unresolved_reasons"):
                    for stage in resolved:
                        characterized.get(mapping, {}).pop(stage, None)
                characterized.setdefault("characterized_inputs", {})[field] = {
                    "value": link[field], "source": receipt["source"], "scope": receipt["scope"],
                }
        links.update(resolved_links)
    for name, link in net_links.items():
        declaration = data["system"].get(name.removeprefix("fabric_"))
        if not isinstance(declaration, Mapping):
            continue
        asserted = {field for field in ("energy_pj_per_bit", "activity", "leakage_w_per_lane")
                    if assertions and f"links.{name}.{field}" in assertions.entries}
        apply_kr4_link_default(links[name], declaration["attachment"],
                               priced=declaration.get("price_energy", True), asserted=asserted)
    placed, branch_links = None, {}
    for name, network in data["system"].items():
        if isinstance(network, Mapping) and "interposer_pitch_um" in network and (not placement or name != "within"):
            raise ValueError(f"hardware.system.{name}.interposer_pitch_um: requires placed within-package ports")
        if isinstance(network, Mapping) and "shared_directions" in network and (not placement or name != "within"):
            raise ValueError(f"hardware.system.{name}.shared_directions: requires placed within-package ports")
    if placement:
        for host in dies:
            used[host]  # Install the resource ledger for every placed die.
        placed_routes, tier_routes, branch_links = floorplan_fabric.placed_delivery(
            placement, levels, topology, links, used, profile, timing)
        placed = placed_routes, tier_routes
        system["interconnect"] = dict(system["interconnect"])
        floorplan_network.apply_network_wires(placement, links, fabric)
        if fabric:
            primary = fabric.get("between", fabric.get("within"))
            system["interconnect"]["links_per_chip"] = primary["active_links_per_chip"]
    delivery, carrier_detail = _add_delivery(data, compute, carrier, levels, topology, links, used, profile, timing,
                                             placed, assertions)
    from vlsr.power_delivery import derived_delivery

    pdn_fields = []
    attached = [(tier["host"], tier["attachment"]) for tier in topology.values()]
    attached.extend((row["host"], row["attachment"]) for key in ("within", "between")
                    if (row := data["system"].get(key)) is not None)
    if carrier_detail:
        attached.append((carrier_detail["from"], data["carrier_link"]["attachment"]))
    for host, attachment in attached:
        medium = _sku(attachment, "attachments")
        if "data_fraction_source" in medium:
            pdn_fields.append((host, medium["kind"], medium["pitch_um"]))
        elif escape := medium.get("edge_escape"):
            pdn_fields.append((host, medium["kind"], escape["bump_pitch_um"]))
    if layered:
        for row in network_records.values():
            for channel in (row, row.get("uplink_channel") or {}):
                if escape := channel.get("edge_escape"):
                    pdn_fields.append((row["host"], "interposer_25d", escape["bump_pitch_um"]))
    derived_grids = derived_delivery(pdn_fields, dies, power_delivery, wafer_grid)
    if placement and carrier:
        # One shared bond carries requests and payload between all banks and
        # the carrier. Keep its physical aggregate rate when billing visits.
        bond = links["carrier_bond"]
        bond["shared_directions"] = True
        branch_links["carrier_bond"] = [{"family": "carrier bond", "length_mm": carrier_detail["route_mm"],
                                         "latency_ns": bond["latency_ns"], "lane_count": bond["lanes"],
                                         "bandwidth_bytes_per_s": carrier_detail["capacity_bytes_per_s"],
                                         "link_model": bond}]
    wafer_stitch = {}
    physical_nodes = []
    if wafer_grid is not None:
        from vlsr.wafer import compile_stitch

        link, wafer_stitch, physical_nodes = compile_stitch(stitch, compute, profile, topology, levels, wafer_grid)
        if timing:
            nominal = routing_clock(profile)
            if clock_mode(data) == "independent":
                nominal = min(nominal, wafer_stitch["lane_rate_gbps"])
            router = router_pipeline(timing, nominal)
            link["router_pipeline"] = router
            wafer_stitch["router_pipeline"] = router
        links["wafer_stitch"] = link
        used[compute["name"]]["controller_route_mm2"] += wafer_stitch["endpoint_area_mm2_total"]
    interposer = any(link.get("kind") == "interposer_25d" for link in links.values()) or "within" in fabric
    ranks = data["system"]["chips_per_package"]
    # Named designs derive the installed outline from the packed ranks and
    # device rails. An assembly capacity requires a separate process limit.
    catalog_interposer = "within" in fabric or any(
        medium["kind"] == "interposer_25d" and not medium.get("declared")
        for medium in (_sku(tier["attachment"], "attachments") for tier in topology.values())
    )
    declared_interposer = any(
        medium["kind"] == "interposer_25d" and medium.get("declared")
        for medium in (_sku(tier["attachment"], "attachments") for tier in topology.values())
    )
    limit = (interposer_budget()
             if interposer and not layered and (catalog_interposer or not declared_interposer) else None)
    if limit is not None and not placement:
        device_bound = (max(d["area_mm2"] for d in dies.values()) + sum(
            port["outside_area_mm2"] for resources in used.values() for port in resources["edge_ports"]))
        if device_bound * ranks > limit:
            raise ValueError(f"interposer needs at least {device_bound * ranks:.1f} mm² before gaps; "
                             f"the reference interposer budget is {limit:g} mm²")

    layout_source = (layout["source"] if wafer_grid else
                     "Rectangular study outline with separate shoreline and bonded-area budgets.")
    edge_sides = {}
    for die in dies.values():
        resources = used[die["name"]]
        edge_fraction = (float(die["edge_fraction"]) if "edge_fraction" in die else
                         layout_default("edge_fraction", "fraction", bounds=(0, 1)))
        bond_fraction = float(die.get("bond_fraction", layout["maximum_bond_fraction"]))
        if not 0 < edge_fraction <= 1 or not 0 < bond_fraction <= 1:
            raise ValueError("edge_fraction and bond_fraction must be in (0, 1]")
        if not wafer_grid and not placement and die["role"] == "logic":
            _node_die_area(die, resources, profile, edge_fraction,
                           layout_default("interposer_device_clearance_mm", "mm") if resources["edge_ports"] else 0.0)
        width = wafer_grid["outer_straight_edge_mm"] if wafer_grid else math.sqrt(die["area_mm2"])
        height = None
        from vlsr.bus_edge import stack_beside
        if die.get("outline_mm") and not wafer_grid:
            width, height = die["outline_mm"]
        if placement:
            edges, bond, edge_available = floorplan_fabric.budget(placement, die, resources)
        else:
            clearance = (layout_default("interposer_device_clearance_mm", "mm") if resources["edge_ports"] else float())
            edges = _layout_edges(die["name"], width, edge_fraction, resources["edge_ports"], clearance,
                                  height, stack=stack_beside(die, topology.values()))
            keepout = layout_default("bond_edge_keepout_mm", "mm")
            bond = _layout_bonds(die["name"], die["area_mm2"], bond_fraction, resources["bond_windows"],
                                 keepout, min(width, height or width))
            edge_available = sum((width if height is None or at in ("north", "south") else height) * edge_fraction for at in edges)
        edge_sides[die["name"]] = edges
        if resources["on_die_mm2"] > die["area_mm2"]:
            raise ValueError(f"{die['name']}: SRAM consumes more area than the die: {resources['on_die_mm2']:.1f} mm² "
                             f"for {', '.join(resources['on_die_tiers'])}, {die['area_mm2']:.1f} mm² available")
        logic_area = profile["logic_area_estimate_mm2"] if die["role"] == "logic" else float()
        controller_area = resources.get("controller_core_mm2", float()) + resources["controller_route_mm2"]
        used_area = (resources["on_die_mm2"] + resources["phy_landing_mm2"] + controller_area + logic_area
                     + resources["additional_phy_mm2"])
        if placement:
            block_area = sum(block.rect.area for block in placement.blocks[die["name"]].values())
            used_area = (max(block_area, resources["on_die_mm2"] + resources["phy_landing_mm2"] + logic_area)
                         + controller_area + resources["additional_phy_mm2"])
        if power_delivery and die["name"] == power_delivery["die"] and "first_droop" in power_delivery:
            decap_area = power_delivery["first_droop"]["decap_area_mm2"]
            if decap_area > die["area_mm2"] - used_area:
                raise ValueError(f"hardware.power_delivery.first_droop: decap needs {decap_area:g} mm² on {die['name']}; "
                                 f"{max(0.0, die['area_mm2'] - used_area):g} mm² of the die remains")
            resources["decap_mm2"] = decap_area
            used_area += decap_area
        if used_area > die["area_mm2"]:
            raise ValueError(f"{die['name']} needs {used_area:.1f} mm² for compute, SRAM, controllers and routing, "
                             f"only {die['area_mm2']:.1f} mm² available (logic {logic_area:.1f}, on-die tiers "
                             f"{resources['on_die_mm2']:.1f}, PHY landing {resources['phy_landing_mm2']:.1f}, "
                             f"controllers {controller_area:.1f}, additional PHY {resources['additional_phy_mm2']:.1f}, "
                             f"decap {resources.get('decap_mm2', 0.0):.1f} mm²)")
        edge_total = sum(port["mm"] for ports in edges.values() for port in ports)
        die["placement_budget"] = dict(resources, edge_used_mm=edge_total,
                                        edge_available_mm=edge_available,
                                        sides=edges, bond_available_mm2=bond, die_used_mm2=used_area,
                                        source=layout_source)
    if placement:
        outline = placement.package.area if placement.package and interposer else None
    elif interposer:
        outline = _outline_area(dies, edge_sides, ranks)
        if limit is not None and outline > limit:
            raise ValueError(f"interposer placement envelope needs {outline:.1f} mm², only {limit:g} mm² available")
    else:
        outline = None

    footprint = max(d["area_mm2"] for d in dies.values())
    package_kind = ("3d" if carrier or any(m["location"] == "stacked_3d" for m in levels) else
                    "2.5d" if interposer else "2d")
    meta = {
        "declared_initial_rows": [tier["name"] for tier in data["tiers"] if "initial_row_state" in tier],
        "declared_controller_pipelines": [tier["name"] for tier in data["tiers"] if "controller_pipeline" in tier],
        "fabric": {"logic": {k: v for k, v in profile.items() if k != "compute"}, "dies": list(dies.values()),
                   "memory": topology, "networks": fabric, "ranks_per_package": ranks,
                   "packages": data["system"]["packages"], "interposer_outline_mm2": outline,
                   "controller_routes": delivery, "carrier_link": carrier_detail,
                   "wafer_stitch": wafer_stitch, "physical_nodes": physical_nodes,
                   "timing_pipeline": timing, "layout_clearance_mm": layout["interposer_device_clearance_mm"],
                   "classification": data.get("classification", "reference"), "source": data["source"]},
        "thermal_logic_corner": "NangateOpenCellLibrary_typical.lib",
        "thermal_sram_reference_c": {name: row.get("sram_macro", {}).get("reference_c", td.SRAM_JUNCTION_C)
                                     for name, row in topology.items() if row["bank_regions"]},
        "residency": {"allowed_classes": classes, "auto_classes": auto_classes, "bank_stripe_bytes": {
            name: detail["bank_stripe_bytes"] for name, detail in topology.items()
            if detail["bank_stripe_bytes"] and "cache" not in detail},
            "bank_regions": {name: detail["bank_regions"] for name, detail in topology.items()
                             if detail["bank_regions"] and "cache" not in detail}},
        "thermal_attribution": {"link_die_fraction": layout_default("external_link_on_die_fraction", "fraction",
                                                                    bounds=(0, 1)), "source": layout_source,
                                "assumptions": {"link_die_fraction": layout["assumptions"]["external_link_on_die_fraction"]}},
    }
    if any(level.get("scope") == "per_package" for level in levels):
        meta["chips_per_package"] = ranks
    if power_delivery is not None:
        meta["fabric"]["power_delivery"] = power_delivery
    if derived_grids:
        meta["fabric"]["pdn_grids"] = derived_grids
    if placement:
        meta["fabric"]["floorplan"] = placement.record()
        meta["fabric"]["floorplan"]["bank_specific_completion"] = any(
            rows[0]["family"] == "SRAM gap" or any(row.get("sources") for row in rows) or any(
                row["lane_count"] != rows[0]["lane_count"] or
                abs(row["length_mm"] - rows[0]["length_mm"]) > 1e-9 for row in rows[1:])
            for rows in branch_links.values())
        meta["floorplan_branches"] = branch_links
        if placement.serving_overrides:
            meta["floorplan_serving_overrides"] = placement.serving_overrides
    if proxies:
        meta["fabric"]["proxy_inputs"] = proxies
    if circuit_details := {name: link.pop("link_circuits") for name, link in links.items() if "link_circuits" in link}:
        meta["fabric"]["link_circuits"] = circuit_details
    if layered:
        meta["backends"] = {"collective": BACKEND}
        meta["fabric"]["network_levels"] = network_records
        meta["fabric"]["network_endpoint"] = endpoint.record()
        meta["fabric"]["network_rank_order"] = placement_order
    elif len(fabric) > 1:
        from vlsr.fabric_collectives import register

        register()
        meta["backends"] = {"collective": "fabric_hierarchy"}
        within_link = links["fabric_within"]
        system["collective_hierarchy"] = {
            "ranks_per_package": ranks, "within": {**{key: value for key, value in fabric["within"].items()
                                                       if key in {"topology", "links_per_chip", "link",
                                                                  "endpoint_energy_split", "switch_forwarding"}},
                                                "link_bandwidth_bytes_per_s": (
                _port_rate(within_link["lanes"], within_link["lane_rate_gbps"]) / (within_link["wires_per_bit"] if placement else 1)),
                "latency_us": within_link["latency_ns"] / 1000,
                                                "ethernet": within_link.get("ethernet"),
                                                "endpoint_bytes_per_s": within_link.get("endpoint_bytes_per_s"),
                "energy_pj_per_bit": within_link["energy_pj_per_bit"]},
        }
        if placement:
            system["collective_hierarchy"]["placed_networks"] = fabric
            system["collective_hierarchy"]["within"]["links_per_chip"] = fabric["within"]["active_links_per_chip"]
    cooling = data.get("cooling", {})
    if not isinstance(cooling, Mapping):
        raise ValueError("hardware.cooling: give a mapping of cooler and stack declarations")
    cooling = dict(cooling)
    _keys(cooling, [], ["cooler", "thermal_stack", "wafer_zones"])
    for field, value in cooling.items():
        if field != "wafer_zones" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"hardware.cooling.{field}: give a nonempty name or path")
    if "wafer_zones" in cooling:
        from vlsr.thermal_wafer import compile_zones

        if not wafer_stitch:
            raise ValueError("hardware.cooling.wafer_zones requires a wafer stitch map")
        wafer_stitch["thermal_zones"] = compile_zones(cooling.pop("wafer_zones"), wafer_stitch)
        if cooler := cooling.pop("cooler", None):
            wafer_stitch["cooler"] = cooler
    if cooling.get("thermal_stack"):
        raise ValueError("hardware.cooling.thermal_stack: archived stacks are standalone HotSpot fixtures. "
                         "Designs generate their stack from the hardware declaration.")
    if profile.get("powered_idle_w"):
        meta["compute_powered_idle_w"] = profile["powered_idle_w"]
        if profile.get("powered_idle_internal_fraction"):
            meta["compute_powered_idle_internal_fraction"] = profile["powered_idle_internal_fraction"]
    fusion = load_yaml(HW_DIR.parent / "fabric" / "execution.yaml")["fusion"]
    if "fusion_patterns" in data:
        patterns = data["fusion_patterns"]
        if (not isinstance(patterns, list) or not patterns
                or any(type(pattern) is not str or pattern not in (*fusion["patterns"], "none")
                       for pattern in patterns) or len(set(patterns)) != len(patterns)
                or ("none" in patterns and patterns != ["none"])):
            raise ValueError("hardware.fusion_patterns must select distinct supported patterns or [none]")
        fusion["patterns"] = patterns
    raw = {
        "name": data["name"], "tech": process.wiring_technology, "compute": profile["compute"],
        "memory": levels, "links": links, "system": system,
        "package": {"kind": package_kind, "area_mm2": footprint, "power_limit_w": power_limit,
                    **({"power_limit_scope": data["power_limit_scope"]} if "power_limit_scope" in data else {}),
                    **cooling, "source": data["source"], "assumptions": data.get("assumptions", {})},
        "thermal": thermal,
        "fusion": fusion,
        "meta": meta,
    }
    if assertions:
        raw = assertions.overlay(raw)
        meta = raw["meta"]
        for row in assertions.receipts.values():
            section, _, field = row["field"].rpartition(".")
            if section.startswith("links."):
                circuit = meta["fabric"].get("link_circuits", {}).get(section.removeprefix("links."), {})
                if not circuit.get("ethernet") and field in circuit.get("characterized_inputs", {}):
                    raise ValueError(f"{row['field']}: conflicts with endpoint_characterization")
        indexed_sources = {row["field"]: row["source"] for row in assertions.receipts.values()}
        for level in raw["memory"]:
            path = f"memory.{level['name']}.indexed_read_issue_ns"
            if path in indexed_sources:
                level.setdefault("assumptions", {})["indexed_read_issue_ns"] = indexed_sources[path]
    for row in raw["memory"]:
        name = row["name"]
        detail = topology[name]
        reasons = {key.removeprefix("missing."): reason
                   for key, reason in detail.get("assumptions", {}).items()
                   if key.startswith("missing.")}
        if not reasons:
            continue
        unresolved = set()
        if row.get("leakage_w") is None:
            unresolved.add(f"memory.{name}.leakage_w")
        pipeline = row.get("controller_pipeline") or {}
        if pipeline.get("qualification") in (None, "unresolved"):
            unresolved.add(f"memory.{name}.controller_physical_implementation")
        path = row.get("link")
        link_names = (path,) if isinstance(path, str) else tuple(path or ())
        for link_name in link_names:
            link = raw["links"][link_name]
            unresolved.update(f"links.{link_name}.{stage}" for stage in link.get("timing_unknown", ()))
            for field in ("energy_pj_per_bit", "leakage_w_per_lane"):
                if link.get(field) is None:
                    unresolved.add(f"links.{link_name}.{field}")
        detail["unresolved_reasons"] = {path: reason for path, reason in reasons.items() if path in unresolved}
    dram_rows = [row for row in raw["memory"] if "dram_energy" in topology[row["name"]]]
    if dram_rows:
        meta["dram_energy_inputs"] = dram_rows
    if (rated or any("rates" in tier for tier in data["tiers"])
            or any(links[key]["energy_pj_per_bit"] is None for key in ("fabric_between", "fabric_within")
                   if key in links)):
        meta["rate_inputs"] = {"compute": raw["compute"], "memory": raw["memory"]}
        meta["authored_rate_evidence"] = {
            "compute": profile["compute"] if rated else [],
            "memory": [row["authored_rates"] for row in topology.values() if "authored_rates" in row],
        }
    if rated:
        meta["fabric_rate_inputs"] = authored
    if any(link.get("ethernet") == "40GBASE-KR4" for link in links.values()):
        meta["fabric_declaration"] = authored
    if serving and (rated or "fabric_declaration" in meta):
        meta["_fabric_serving"] = serving
    if "rate_inputs" in meta:
        from vlsr.rate_hardware import _strip_evidence

        raw = {**raw, "compute": _strip_evidence(raw["compute"]), "memory": _strip_evidence(raw["memory"])}
    if installed_cost is not None:
        raw["meta"]["installed_cost"] = installed_cost
    hw = _hardware_from_rates(raw, assertions=assertions)
    if layered:
        from vlsr.network_levels import explain_levels

        explain_levels(hw, network_records)
    hw.meta["expert_network_input_types"] = {
        f"hardware.system.{name}.{key}": type(data["system"][name][key]).__name__
        for name in fabric for key in ("lane_gbps", "reach_mm", "length_mm")
        if key in data["system"][name] and type(data["system"][name][key]) not in (int, float)
    }
    hw.meta["expert_wire_propagation_ns"] = {
        f"fabric_{name}": attachment_length(medium, network, f"hardware.system.{name}", field=(
            "reach_mm" if "reach_mm" in network else "length_mm"))[0] / propagation_velocity(medium)
        for name in fabric for network in (data["system"][name],)
        for medium in (_sku(network["attachment"], "attachments"),)
    }
    from vlsr.clock_domains import apply_clock_domains

    hw = apply_clock_domains(hw, authored, assertions=assertions)
    if "compute_powered_idle_w" in hw.meta:
        meta["fabric"]["logic"]["powered_idle_w"] = hw.meta["compute_powered_idle_w"]
    _bandwidth_report(hw, topology, profile, classes)
    if placement:
        floorplan_fabric.finish_records(placement, links, topology)
        meta["fabric"]["floorplan"]["route_families"] = floorplan_fabric.route_families(meta["fabric"])
        from vlsr.chip_assembly import chip_overheads
        from vlsr.process_nodes import process_node

        # The chip clock tree is built from the Nangate45 CLKBUF_X3 Liberty view.
        if process_node(profile["node"], f"hardware.dies.{placement.compute}.node").openroad_platform == "nangate45":
            meta["fabric"]["floorplan"]["chip_overheads"] = chip_overheads(
                meta["fabric"]["floorplan"], placement.compute, profile["compute"][0]["freq_ghz"])
    _provision_read_windows(hw, topology)
    _price_registered_delivery_clocks(hw)
    if hw.meta.get("controller_clock_power_w") or hw.meta.get("_clock_bridges"):
        _bandwidth_report(hw, topology, profile, classes)
    between = meta["fabric"].get("link_circuits", {}).get("fabric_between", {})
    optical = between.get("ethernet")
    if isinstance(optical, dict) and optical.get("phy") == "40GBASE-LR4":
        reasons = optical["unresolved_reasons"]
        vendor_fields = {"energy_pj_per_bit", "leakage_w_per_lane"}
        for field in ("actual_endpoint_latency_ns", "energy_pj_per_bit", "leakage_w_per_lane",
                      "mac_client_dma_and_intake", "mac_client_framing_and_tail_completion"):
            if field not in reasons:
                continue
            vendor = field in vendor_fields
            hw.meta.setdefault("unpublished_inputs", {}).setdefault(f"links.fabric_between.{field}", {
                "classification": "not published by the vendor" if vendor else "not specified by the standard",
                "source": (optical.get("module_power_budget", {}).get("source", optical["source"])
                           if vendor else optical["source"]),
                "scope": reasons[field],
                "status": "unavailable",
            })
    for row in topology.values():
        row.pop("authored_rates", None)
    between = meta["fabric"].get("link_circuits", {}).get("fabric_between", {})
    if between.get("ethernet") == KR4:
        fields = (
            "actual_endpoint_latency_ns", "energy_pj_per_bit", "leakage_w_per_lane",
            "mac_client_dma_and_intake", "mac_client_framing_and_tail_completion",
        )
        reasons = between["unresolved_reasons"]
        if disclosures := {
            f"links.fabric_between.{field}": {
                "classification": "not specified by the standard",
                "source": between["requirements"]["source"],
                "scope": reasons[field].removeprefix(KR4_UNSPECIFIED),
                "status": "unavailable",
            }
            for field in fields if field in reasons
        }:
            hw.meta.setdefault("unpublished_inputs", {}).update(disclosures)
    _record_hbm3_input_gaps(hw)
    return hw


def explain_fabric(data):
    return describe_fabric(compile_fabric(data))


def describe_fabric(hardware):
    from vlsr.clock_domains import report_domains

    return {"fabric": hardware.meta["fabric"], "memory": [asdict(level) for level in hardware.memory],
            **({"clock_domains": report_domains(hardware)} if "_clock_domains" in hardware.meta else {}),
            "links": {name: asdict(link) for name, link in hardware.links.items()}}



_LOGIC_OVERRIDE_INPUTS = {
    "logic.matrix_rows", "logic.matrix_tile_rows", "logic.matrix_tile_columns", "logic.matrix_tile_latency",
    "logic.matrix_output_delay", "logic.mac_pipeline_stages",
    "logic.fold_pipelining", "logic.split_reduction", "logic.weight_load_rows_per_cycle", "logic.weight_load_mode",
    "logic.partial_sum_unit",
    "logic.vector_lanes", "logic.vector_dividers", "logic.vector_pipeline_registers", "logic.vector_arithmetic",
    "logic.vector_banks_per_array",
}
_REMOVED_LOGIC_OVERRIDE_INPUTS = {"logic.exponential_issue", "logic.special_function_pipelines"}


def _optional_characterization_override(path):
    from vlsr.rate_evidence import _ATTACHMENT_MEASUREMENTS

    return (path in {"carrier_link.endpoint_characterization",
                     "system.within.endpoint_characterization", "system.between.endpoint_characterization"}
            or (path.startswith("tiers.") and path.count(".") == 2
                and path.rsplit(".", 1)[1] in (*_ATTACHMENT_MEASUREMENTS, "endpoint_characterization")))


def _fabric_override_parent(data, path):
    components = path.split(".")
    parent = data
    for component in components[:-1]:
        if isinstance(parent, list):
            parent = next((row for row in parent if isinstance(row, dict) and row.get("name") == component), None)
        elif isinstance(parent, dict):
            parent = parent.get(component)
        else:
            break
    key = components[-1]
    if (isinstance(parent, dict) and key not in {"source", "name", "format"}
            and (key in parent or _optional_characterization_override(path))):
        return parent, key
    return None, key


def _fabric_tier_override_baseline(data, tiers):
    from vlsr.evaluate import _coerce

    if "tiers" not in data:
        raise ValueError("unknown fabric input 'tiers'; change technology or geometry inputs, not derived rates")
    return {**data, "tiers": _coerce(tiers)}


def split_fabric_overrides(data, overrides, assertion_fields):
    """Resolve asserted and authored inputs before applying compiled field edits."""
    from vlsr.chip_names import normalize_overrides
    from vlsr.rate_evidence import _blocks

    overrides = normalize_overrides(overrides)
    if "tiers" in overrides:
        data = _fabric_tier_override_baseline(data, overrides["tiers"])
        overrides["tiers"] = data["tiers"]
    rate_blocks = dict(_blocks(data))
    rate_prefixes = tuple(path + "." for path in rate_blocks)
    rate_paths = {
        (path.removeprefix("logic.") if path.startswith("logic.") else
         f"memory.{path.removeprefix('tiers.').removesuffix('.rates')}"): path
        for path in rate_blocks
    }
    assertions, declared, compiled = {}, {}, {}
    for path, value in overrides.items():
        if (assertion := assertion_fields.get(path)) is not None:
            assertions[assertion] = value
            continue
        if path.startswith(rate_prefixes) or path in _LOGIC_OVERRIDE_INPUTS | _REMOVED_LOGIC_OVERRIDE_INPUTS:
            declared[path] = value
            continue
        block = max((key for key in rate_paths if path.startswith(key + ".")), key=len, default=None)
        if block is not None:
            declared[rate_paths[block] + path[len(block):]] = value
        elif _fabric_override_parent(data, path)[0] is not None:
            declared[path] = value
        else:
            compiled[path] = value
    return assertions, declared, compiled


def override_fabric(data, overrides):
    """Change existing design inputs, then let the physical compiler revalidate."""
    from vlsr.chip_names import normalize_hardware, normalize_overrides
    from vlsr.evaluate import _coerce

    from vlsr.rate_evidence import (_ATTACHMENT_MEASUREMENTS, _blocks, _named_records,
                                         invalidate_inherited_attachment_measurements, override_rate_hardware)

    data = normalize_hardware(data)
    overrides = normalize_overrides(overrides)
    measurements = defaultdict(set)
    baseline = data
    if "tiers" in overrides:
        # Dotted edits refine the replacement tiers, including rate records it introduces.
        baseline = _fabric_tier_override_baseline(data, overrides.pop("tiers"))
        for tier in _named_records(baseline, "tiers", "tiers"):
            measurements[tier["name"]] = tier.keys() & _ATTACHMENT_MEASUREMENTS
    blocks = tuple(path + "." for path, _ in _blocks(baseline))
    rates = {path: value for path, value in overrides.items() if path.startswith(blocks)}
    result = override_rate_hardware(baseline, rates) if rates else deepcopy(baseline)
    for path, value in overrides.items():
        if path == "logic.exponential_issue":
            raise ValueError("logic.exponential_issue was replaced by logic.vector_lanes and logic.vector_pipeline_registers; "
                             "remove logic.exponential_issue")
        if path == "logic.special_function_pipelines":
            raise ValueError("logic.special_function_pipelines was replaced by logic.vector_dividers")
        if path in rates:
            continue
        components = path.split(".")
        if len(components) >= 3 and components[0] == "tiers" and components[2] in _ATTACHMENT_MEASUREMENTS:
            if len(components) > 3:
                raise ValueError(f"hardware.{path}: replace the whole attachment measurement record")
            measurements[components[1]].add(components[2])
        parent = result
        for component in components[:-1]:
            if isinstance(parent, list):
                parent = next((entry for entry in parent if entry["name"] == component), None)
            else:
                parent = parent.get(component)
            if parent is None:
                raise ValueError(f"unknown fabric input {path!r}")
        key = components[-1]
        bank_input = path in _LOGIC_OVERRIDE_INPUTS
        if (not isinstance(parent, dict) or key in {"source", "name", "format"}
                or (key not in parent and not bank_input and not _optional_characterization_override(path))):
            raise ValueError(f"unknown fabric input {path!r}; change technology or geometry inputs, not derived rates")
        parent[key] = _coerce(value)
    invalidate_inherited_attachment_measurements(data, result, measurements)
    return result
