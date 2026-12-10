"""Compile technology, attachment and package descriptions to the evaluation API."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import math

from noblewoods.evaluate import BITS_PER_BYTE, HZ_PER_GHZ, NS

from noblewoods.backends import ramulator
from noblewoods.backends.hotspot import _ZERO_C_K
from noblewoods.dram_timing import derive_dram_timing, dram_bandwidth
from noblewoods.fabric_path_timing import apply_phy_timing, controller_pipeline, router_pipeline, timing_profiles
from noblewoods.presets import HW_DIR
from noblewoods.presets import tile_derivations as td
from noblewoods.spec import hardware_from_dict, load_yaml, parse_bandwidth, parse_bytes


FORMAT = "noblewoods.fabric/1"


@lru_cache
def catalog():
    return load_yaml(HW_DIR.parent / "fabric" / "catalog.yaml")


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
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise ValueError(f"{label} must be positive")
    return n


def _count(n, label):
    if type(n) is not int or n < 1:
        raise ValueError(f"{label} must be a positive integer")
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
    try:
        record = catalog()[section][name]
        geometry = record.get("pad_geometry")
        if geometry:
            pads = catalog()["attachments"][geometry]
            return {**record, "pitch_um": pads["pitch_um"], "data_fraction": pads["data_fraction"],
                    "derive": {**record["derive"], "pitch_um": pads["pitch_um"]}}
        return record
    except KeyError:
        raise ValueError(f"unknown {section} {name!r}; available: {', '.join(catalog()[section])}") from None


def _port_rate(lanes, lane_rate):
    return lanes * lane_rate * HZ_PER_GHZ / BITS_PER_BYTE


def _port_count(bandwidth, lane_rate):
    return math.ceil(bandwidth / _port_rate(1, lane_rate) - math.ulp(bandwidth / _port_rate(1, lane_rate)))


def _link(medium, bandwidth, length, physical_lanes=None):
    """A sized parallel port plus PHY and propagation costs at the stated route length."""
    if "derive" in medium:
        from silicon.links import characterize_link

        lanes = physical_lanes or _port_count(bandwidth, medium["gbps_per_lane"])
        derived = asdict(characterize_link("fabric_port", td.SILICON_TECH, lanes=lanes,
                                            source=medium["source"], **{key: value for key, value in medium["derive"].items()
                                                                        if key not in {"source", "assumptions"}}))
        derived.pop("name")
        derived["latency_ns"] += length / medium["propagation_mm_per_ns"]
        derived["assumptions"]["latency_ns"] = ("Vertical interface delay from silicon.links plus propagation in "
                                                  "the separately declared endpoint extension.")
        return derived
    lanes = physical_lanes or _port_count(bandwidth, medium["gbps_per_lane"])
    lane_rate = bandwidth * BITS_PER_BYTE / (lanes * HZ_PER_GHZ)
    if lane_rate > medium["gbps_per_lane"] + math.ulp(medium["gbps_per_lane"]):
        raise ValueError(f"attachment needs {lane_rate:g} Gb/s on each of {lanes} physical lanes, "
                         f"only {medium['gbps_per_lane']:g} Gb/s per lane available")
    # Fixed PHY characterization includes its own internal delay. Propagation time prices
    # the represented path separately. The energy is not rescaled away from its cited scope.
    ns = medium["latency_ns"] + length / medium["propagation_mm_per_ns"]
    return {
        "kind": medium["kind"], "activity": td.DATA_ACTIVITY, "energy_pj_per_bit": medium["energy"],
        "lanes": lanes, "lane_rate_gbps": lane_rate,
        "wires_per_bit": catalog()["layout"]["parallel_wires_per_bit"],
        "latency_ns": ns, "read_host_share": medium.get("host_read_share"),
        "source": medium["source"],
        "assumptions": {
            "latency_ns": "Fixed endpoint latency plus route propagation at the catalog velocity. Interface scheduling and queuing are separate.",
            "energy_pj_per_bit": "Fixed endpoint or connection proxy at its cited operating point; route-length-dependent energy is modeled on the 45 nm controller wires.",
            "leakage_w_per_lane": "The selected external source does not isolate endpoint idle. No independent PHY idle is charged.",
        },
    }


def _port_geometry(used, medium, host, bandwidth, count, owner, *, edge_floor=None, overlap=None, outside_area=None):
    """Assign each endpoint a continuous edge segment or a dedicated overlap window."""
    gbps = bandwidth * BITS_PER_BYTE / HZ_PER_GHZ
    if medium["geometry"] == "edge":
        edge = max(edge_floor or float(), gbps / medium["gbps_per_mm"])
        used[host]["edge_ports"].extend({"owner": owner, "mm": edge, "outside_area_mm2": outside_area or float()}
                                      for _ in range(count))
        return {"edge_mm_per_host": edge * count}
    if medium["geometry"] == "area":
        pitch_mm = medium["pitch_um"] / 1000
        bond_area = gbps / medium["gbps_per_lane"] * pitch_mm**2 / medium["data_fraction"]
        stack_area = max(overlap or float(), bond_area)
        used[host]["bond_windows"].extend({"owner": owner, "area_mm2": stack_area, "pad_area_mm2": bond_area}
                                         for _ in range(count))
        return {"bond_area_mm2_per_host": stack_area * count, "pad_area_mm2_per_stack": bond_area}
    return {}


def _layout_edges(name, width, fraction, ports, clearance):
    """Pack each endpoint on one square-die side. Outside devices occupy a second rail."""
    available = width * fraction
    sides = {side: [] for side in ("north", "east", "south", "west")}
    for port in sorted(ports, key=lambda p: -max(p["mm"], math.sqrt(p["outside_area_mm2"]))):
        outline = math.sqrt(port["outside_area_mm2"])
        rail = outline + clearance if outline else float()
        chosen = next((side for side in sides.values()
                       if sum(p["mm"] for p in side) + port["mm"] <= available
                       and sum(p["rail_mm"] for p in side) + rail <= width), None)
        if chosen is None:
            required = sum(p["mm"] for p in ports)
            raise ValueError(f"{name}: {port['owner']} occupies {port['mm']:.2f} mm contiguous edge and "
                             f"{rail:.2f} mm interposer rail, with only {available:.2f} mm edge and {width:.2f} mm rail "
                             f"per side; total demand {required:.2f} mm across the four sides")
        chosen.append({**port, "rail_mm": rail})
    return sides


def _layout_bonds(name, area, fraction, windows, keepout):
    """Pack overlap windows on a square face with an explicit peripheral keep-out."""
    side = min(math.sqrt(area * fraction), math.sqrt(area) - keepout - keepout)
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
    logic_side = max(math.sqrt(d["area_mm2"]) for d in dies.values())
    rail = defaultdict(float)
    for sides in edge_sides.values():
        for side, ports in sides.items():
            rail[side] = max(rail[side], *(p["rail_mm"] for p in ports), float())
    return ranks * (logic_side + rail["east"] + rail["west"]) * (logic_side + rail["north"] + rail["south"])


def _sram(tier, sku, node, timing):
    if node != "freepdk45":
        raise ValueError("SRAM uses characterized FreePDK45 macros; modern-node transfer is not calibrated")
    capacity = parse_bytes(tier.get("size") or sku.get("capacity"))
    banks = _count(tier.get("regions", sku["regions"]), "SRAM regions")
    words_per_region = _count(tier.get("active_banks_per_region", sku["active_banks_per_region"]), "active SRAM banks per region")
    derivation = td.sram(True, capacity_bytes=capacity,
                         port_bits_per_cycle=banks * words_per_region * td.SRAM_WORD_BITS,
                         distribution_regions=banks)
    m = dict(derivation["fields"])
    write_increment = derivation["macro_pj_per_bit"]["write"] - derivation["macro_pj_per_bit"]["read"]
    efficiency = sku["ideal_access_efficiency"]
    m.update(random_access_efficiency=efficiency, stream_efficiency=efficiency, io_included=False,
             access_granularity_bytes=td.SRAM_WORD_BITS / BITS_PER_BYTE,
             write_energy_pj_per_bit=m["energy_pj_per_bit"] + write_increment)
    m["assumptions"] = {**m.get("assumptions", {}),
        "bandwidth": "One conflict-free stream across the stated active single-ported macros per region at 0.5 GHz.",
        "random_access_efficiency": "Banked gathers use the aggregate port ceiling. Port oversubscription across regions is not modeled.",
        "leakage_w": "Fits to three structural macro measurements; 50 C multiplier measured on one macro.",
        "area_mm2": "Raw FreePDK45 macro placement, linear composition; upper-metal distribution outside cell area.",
    }
    if timing:
        distribution = derivation["htree"]["distribution_latency_ns"]
        m["latency_ns"] += distribution
        m["assumptions"]["latency_ns"] = (
            "FreePDK45 OpenRAM clock-to-data plus address and data propagation, each over the bank-local H-tree."
        )
        if "write_latency_ns" not in tier:
            m["write_latency_ns"] = distribution + 1 / td.SRAM_CLOCK_GHZ
            m["assumptions"]["write_latency_ns"] = (
                "The interface completes a write at the end of one rated synchronous cycle, plus the shared "
                "address/data H-tree traversal. The OpenRAM 512 × 64 1RW Liberty minimum period supports "
                "the selected clock. It does not isolate bitcell commit time."
            )
    return m


def _dram(tier, sku):
    source = sku["source"]
    backend = sku["backend"]
    capacity = parse_bytes(sku["capacity"])
    bandwidth = parse_bandwidth(sku["bandwidth"])
    service = sku["service_latency_ns"]
    if backend == "hbm":
        from noblewoods.derivations.dram_efficiency import hbm_idle

        characterization = ramulator.load_table("hbm3")
        read = next(row for row in characterization["results"] if row["pattern"]["kind"] == "stream_read")
        m = {"energy_pj_per_bit": read["pj_per_bit_incremental"], "io_included": read["io_included"],
             "drives_link": True, "leakage_w": hbm_idle()["measured_w_per_stack"],
             "source": ("bib:olgun2026understanding. Ayna activity energy from the archived HBM3 read-current "
                        "calculation, including device-side read I/O. https://arxiv.org/abs/2610.14244"),
             "assumptions": {
                 "energy_pj_per_bit": "Use Ayna's H200 current model for this HBM stack; replace with rail measurements for the specified device and access mix.",
                 "leakage_w": "H200 measured idle memory power apportioned across its active stacks. Rail and refresh scope varies by device; replace with matched standby measurements.",
             }}
    elif backend in {"lpddr", "ddr"}:
        model = catalog()["layout"]
        energy_technology = "ddr5" if backend == "ddr" else "lpddr5x"
        m = ramulator.emit_memory_level(energy_technology, channels=model["device_characterization_channels"],
                                       name=tier["name"], link="unused", staged_through=[], location="off_package",
                                       stream_read_fraction=model["device_characterization_read_fraction"],
                                       random_row_bytes=td.HBM_ROW_BYTES,
                                       channel_interleave_bytes=td.HBM_CHANNEL_INTERLEAVE_BYTES)
        m["leakage_w"] *= capacity / m["capacity_bytes"]
        m["source"] = (f"Row and column energy for this design use the {energy_technology.upper()} archived DRAMPower current model. "
                       "Board PHY energy is separate.")
        if sku["technology"] == "gddr6":
            m["assumptions"]["energy_pj_per_bit"] = ("LPDDR5X core energy proxy only, from Micron Y52Q. "
                                                     "Replace with matched GDDR6 current data and a device rail model.")
            m["assumptions"]["leakage_w"] = ("LPDDR5X standby per capacity used as a proxy. "
                                            "Replace with the GDDR6 component's idle rail measurements.")
    elif backend == "sedram":
        m = td.dram3d()
        m.pop("derivation", None)
        m["leakage_w"] *= capacity / m["capacity_bytes"]
        page_bytes = parse_bytes(sku["activation_page"])
        m.update(activation_energy_pj_per_page=m["energy_pj_per_bit"] * page_bytes * BITS_PER_BYTE,
                 activation_page_bytes=page_bytes,
                 channel_interleave_bytes=td.HBM_CHANNEL_INTERLEAVE_BYTES,
                 energy_pj_per_bit=sku["read_burst_pj_per_bit"],
                 write_energy_pj_per_bit=sku["write_burst_pj_per_bit"])
        m["assumptions"] = {
            "energy_pj_per_bit": "Related 4 Gb demonstrator read-burst power at its test rails. Separate activation and host receiver proxies apply.",
            "write_energy_pj_per_bit": "Related 4 Gb demonstrator write-burst power at its test rails. Burst-dependent background cannot be isolated.",
            "activation_energy_pj_per_page": "HBM3 ACT/PRE per-bit estimate scaled to the SeDRAM proxy's modeled open-page size.",
            "leakage_w": ("Capacity-scaled LPDDR5X idle core power (precharged standby plus refresh). "
                          "Overlap with direct-stack burst background remains unquantified."),
        }
        m["source"] = "Wang et al. read and write burst measurements; HBM3 activation and LPDDR5X idle core power proxies."
    else:
        raise ValueError(f"unsupported memory backend {backend!r}")
    m["latency_ns"] = service
    m.setdefault("channel_interleave_bytes", td.HBM_CHANNEL_INTERLEAVE_BYTES)
    m["assumptions"]["latency_ns"] = "Catalog command-service latency proxy where exact device-level timing is unavailable."
    m.update(capacity_bytes=capacity, bandwidth_bytes_per_s=bandwidth,
             technology=sku["technology"], source=f"{source} Energy model: {m['source']}")
    return m


def _reticle_inventory(amount, grid, label):
    per_region, remainder = divmod(amount, grid["rows"] * grid["columns"])
    if remainder:
        raise ValueError(f"{label} cannot be striped equally across the wafer grid")
    return per_region * grid["regions"]


def _level(tier, dies, used, timing=None, host_clock_ghz=None, wafer_grid=None):
    _keys(tier, ["name", "technology", "attachment", "host"],
          ["instances", "size", "regions", "active_banks_per_region", "classes", "auto_classes", "holds", "staged_through",
           "staging_buffer_bytes", "length_mm", "channel_interleave_bytes", "dram_timing_overrides", "source", "assumptions",
           "controller_pipeline", "request_path", "initial_row_state", "write_latency_ns"])
    sku = _sku(tier["technology"], "memory")
    medium = _sku(tier["attachment"], "attachments")
    if tier["attachment"] not in sku["attachments"]:
        raise ValueError(f"{tier['technology']} cannot use {tier['attachment']}; choose {sku['attachments']}")
    host = tier["host"]
    if host not in dies:
        raise ValueError(f"{tier['name']}: host {host!r} is not a declared die")
    die = dies[host]
    if wafer_grid is not None:
        if sku["backend"] != "openram" or tier["attachment"] != "on_die" or tier.get("staged_through"):
            raise ValueError("wafer-stitch mesh currently requires all tiers to be local SRAM without intermediary stages")
        size = parse_bytes(tier.get("size") or sku.get("capacity"))
        regions = _count(tier.get("regions", sku["regions"]), "SRAM regions")
        tier = {**tier, "size": _reticle_inventory(size, wafer_grid, f"wafer tier {tier['name']!r} bytes"),
                "regions": _reticle_inventory(regions, wafer_grid, f"wafer tier {tier['name']!r} bank groups")}
    instances = _count(tier.get("instances", catalog()["layout"]["default_instances"]), "memory instances")
    if sku["backend"] != "openram" and set(tier) & {"size", "regions", "active_banks_per_region"}:
        raise ValueError(f"{tier['technology']} fixes device capacity and per-device bandwidth; set instances instead")
    length = float(tier.get("length_mm", medium.get("reference_route_mm", medium["reach_mm"])))
    if not math.isfinite(length) or not 0 <= length <= medium["reach_mm"]:
        raise ValueError(f"{tier['name']}: {length:g} mm exceeds {tier['attachment']} reach")
    local = medium["geometry"] == "local"
    m = _sram(tier, sku, die["node"], timing) if sku["backend"] == "openram" else _dram(tier, sku)
    if sku.get("source") and sku["backend"] == "openram":
        m["source"] = f"{sku['source']} {m['source']}"
    bandwidth = m["bandwidth_bytes_per_s"]
    area = m.get("area_mm2", sku.get("footprint_mm2", float()))
    if medium["kind"] == "interposer_25d" and area:
        gap = catalog()["layout"]["interposer_device_clearance_mm"]
        if length < gap:
            raise ValueError(f"{tier['name']}: interposer route {length:g} mm crosses a {gap:g} mm die clearance")
    reservations = _port_geometry(used, medium, host, bandwidth, instances, tier["name"],
                                  edge_floor=sku.get("edge_mm", float()), overlap=area,
                                  outside_area=area if medium["kind"] == "interposer_25d" else 0)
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
        m[key] *= instances
    # The configured SRAM banks have single shared ports, and DRAM reads and writes share DQ.
    m["shared_ceiling_bytes_per_s"] = m["bandwidth_bytes_per_s"]
    if sku["backend"] == "openram":
        if {"dram_timing_overrides", "channel_interleave_bytes"} & tier.keys():
            raise ValueError(f"{tier['name']}: DRAM timings and channel striping apply only to a DRAM technology")
    else:
        m["dram_timing"] = derive_dram_timing(
            sku["technology"], m["bandwidth_bytes_per_s"], instances=instances, io_bits=sku["io_bits"],
            instance_capacity_bytes=parse_bytes(sku["capacity"]), overrides=tier.get("dram_timing_overrides"),
        )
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
    m["area_mm2"] = area * instances
    link = None
    if not local:
        m["link"] = f"{tier['name']}_attachment"
        physical_lanes = sku.get("io_bits")
        link = _link(medium, bandwidth * instances, length, physical_lanes * instances if physical_lanes else None)
        if timing:
            dram = m.get("dram_timing")
            apply_phy_timing(link, tier["attachment"], medium, length, corner=timing,
                             command_clock_ghz=1 / dram["clock_ns"] if dram else None)
    else:
        m.pop("link", None)
        if timing and die["role"] == "logic":
            m.setdefault("request_path", [])
            m.setdefault("controller_pipeline", controller_pipeline(
                timing, tier["attachment"], td.SRAM_CLOCK_GHZ, host_clock_ghz=host_clock_ghz,
                device_links=0, dram=False,
            ))
    if tier.get("source"):
        m["source"] += f" Configuration: {tier['source']}"
    detail = {"delivery": "bank-local SRAM H-tree" if local else "controller to bank-local ports",
              "technology": tier["technology"], "attachment": tier["attachment"], "host": host,
              "instances": instances, "route_mm": length, "max_reach_mm": medium["reach_mm"],
              "area_mm2": area * instances, "latency_ns": m.get("latency_ns"),
              "source": m["source"], "assumptions": {
                  **sku.get("assumptions", {}), **m["assumptions"], **tier.get("assumptions", {}),
              },
              "bank_regions": tier.get("regions", sku["regions"]) if sku["backend"] == "openram" else None,
              "bank_stripe_bytes": (tier.get("regions", sku["regions"]) * td.SRAM_WORD_BITS / BITS_PER_BYTE
                                    if sku["backend"] == "openram" else None),
              **reservations}
    proxies = {**_proxy_inputs(sku.get("proxy_inputs", {})), **_proxy_inputs(medium.get("proxy_inputs", {}))}
    if proxies:
        detail["proxy_inputs"] = proxies
    if link:
        detail["phy"] = {"lanes": link["lanes"], "lane_rate_gbps": link.get("lane_rate_gbps", medium.get("gbps_per_lane")),
                         "scope": "per rank; " + ("published device data lanes" if physical_lanes
                                                   else "parallel lanes sized to allocated payload bandwidth")}
    return m, link, detail


def _minimum_ports(topology, group):
    if topology == "fully_connected":
        return group - 1
    if topology == "switch":
        return catalog()["layout"]["switch_minimum_peer_ports"]
    if topology == "ring":
        return min(2, group - 1)
    if topology in {"torus2d", "torus3d", "mesh2d"}:
        from noblewoods.backends.builtin import default_dims

        return sum(min(2, side - 1) for side in default_dims(group, topology))
    raise ValueError(f"unknown logic network topology {topology!r}")


def _network_link(network, dies, used, group, timing=None):
    _keys(network, ["attachment", "host", "lanes", "lane_gbps", "links_per_rank", "topology"], ["reach_mm", "length_mm", "source", "assumptions"])
    medium = _sku(network["attachment"], "attachments")
    host = network["host"]
    if host not in dies:
        raise ValueError(f"logic link host {host!r} is not a declared die")
    if dies[host]["role"] != "logic":
        raise ValueError(f"logic link host {host!r} must be a logic die")
    lanes = _count(network["lanes"], "network lanes")
    # Network widths are lane counts and rates (equivalent full-duplex pairs for SerDes).
    # Nominal operating limits are checked separately from routing density.
    rate = _positive(network["lane_gbps"], "network lane rate")
    if rate > medium["gbps_per_lane"]:
        raise ValueError(f"{rate:g} Gb/s/lane is unsupported by logic link {network['attachment']}")
    if "reach_mm" in network and "length_mm" in network:
        raise ValueError("state only length_mm for the network route length")
    length = float(network.get("length_mm", network.get("reach_mm", medium["reference_route_mm"])))
    if not 0 <= length <= medium["reach_mm"]:
        raise ValueError(f"logic link length {length:g} mm exceeds {network['attachment']} reach")
    ports = _count(network["links_per_rank"], "links per rank")
    required = _minimum_ports(network["topology"], group)
    if ports < required:
        raise ValueError(f"{network['topology']} over {group} peers requires {required} ports per rank, got {ports}")
    bw = _port_rate(lanes, rate)
    _port_geometry(used, medium, host, bw, ports, network["attachment"])
    link = _link(medium, bw, length, lanes)
    if timing:
        apply_phy_timing(link, network["attachment"], medium, length, corner=timing, lane_gbps=rate)
    if network.get("source"):
        link["source"] += f" Configuration: {network['source']}"
    return link, {"topology": network["topology"], "links_per_chip": ports}


def _assemble_network(system, dies, used, timing=None):
    _keys(system, ["packages", "ranks_per_package"], ["within", "between", "wafer_stitch", "source", "assumptions"])
    packages = _count(system["packages"], "packages")
    ranks = _count(system["ranks_per_package"], "ranks per package")
    system = {key: val for key, val in system.items() if val is not None}
    if set(system) & {"within", "between"} != ({"within"} if ranks > 1 else set()) | (
            {"between"} if packages > 1 else set()):
        raise ValueError("provide system.within for multi-rank packages and system.between for multi-package systems; "
                         "use null to remove an inherited link for a single rank or package")
    if "within" in system and system["within"]["attachment"] != "cache_bridge":
        raise ValueError("use the interposer/bridge attachment for an intra-package collective")
    if "between" in system and system["between"]["attachment"] not in {"scaleup_board", "scaleup_optical"}:
        raise ValueError("use a board or optical attachment for an inter-package collective")
    names = set(system) & {"within", "between"}
    links = {}
    interconnects = {}
    for name in sorted(names):
        links[f"fabric_{name}"], interconnects[name] = _network_link(
            system[name], dies, used, ranks if name == "within" else packages, timing)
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
              ["count", "edge_fraction", "bond_fraction", "controller_length_mm", "source", "assumptions"])
        if _count(die.get("count", limits["dies_per_record"]), "physical die count") != limits["dies_per_record"]:
            raise ValueError(f"{die['name']}: one connected physical die per die record; use package ranks to scale out")
        die["count"] = limits["dies_per_record"]
        die["area_mm2"] = _positive(die["area_mm2"], "physical die area")
        is_wafer = data["logic"]["profile"] == "wafer_like" and die["role"] == "logic"
        outline_limit = limits["wafer_budget_mm2"] if is_wafer else limits["reticle_budget_mm2"]
        if die["area_mm2"] > outline_limit:
            raise ValueError(f"{die['name']} requests {die['area_mm2']:g} mm², above the {outline_limit:g} mm² "
                             "outline limit for this die class")
        if die["node"] != "freepdk45":
            raise ValueError(f"{die['name']}: choose freepdk45 for a characterized 45 nm logic/SRAM carrier")
        if die["role"] not in {"logic", "io"}:
            raise ValueError(f"{die['name']}: unsupported die role {die['role']!r}")
    compute = [die for die in dies.values() if die["role"] == "logic"]
    carrier = [die for die in dies.values() if die["role"] == "io"]
    if len(compute) != 1:
        raise ValueError("a rank requires exactly one compute die; disconnected logic dies cannot pool area or throughput")
    decl = data.get("carrier_link")
    if (decl is None and carrier) or len(carrier) > 1 or (decl is not None and len(carrier) != 1):
        raise ValueError("a separate I/O carrier needs an explicit route; declare one carrier die and its carrier_link")
    if decl:
        _keys(decl, ["host", "attachment", "window_mm2"], ["length_mm", "source", "assumptions"])
        if decl["host"] != carrier[0]["name"]:
            raise ValueError("carrier_link.host must name the I/O die connected to the compute die")
    return dies, compute[0], carrier[0] if carrier else None


def _add_delivery(data, die, carrier, levels, topology, links, used, profile, timing=None):
    from noblewoods.fabric_routes import controller_route

    for mem in levels:
        stages = mem.get("staged_through", ())
        for stage in stages:
            detail = topology.get(stage)
            if detail and (detail["host"] != die["name"] or detail["attachment"] != "on_die"):
                raise ValueError(f"{mem['name']}: staging buffer {stage!r} must be in compute-local SRAM; "
                                 "carrier staging requires directional link routing")
    peak = max(profile["ingress"]["peak_bytes_per_s"].values())
    clock = profile["compute"][0]["freq_ghz"]
    nonlocal_levels = [mem for mem in levels if mem.get("link") or topology[mem["name"]]["host"] != die["name"]]
    if not nonlocal_levels:
        return {}, {}

    def route(host):
        name = f"{host['name']}_controller_to_bank"
        link, detail = controller_route(name, host["area_mm2"], profile["array_count"], clock, peak,
                                        route_length_mm=host.get("controller_length_mm"))
        if timing:
            link.update(transfer_clock_ghz=clock, transfer_stripes=profile["array_count"])
        links[name] = link
        used[host["name"]]["controller_route_mm2"] = detail["area_mm2"]
        return name, {**detail, "link": name}

    compute_name, compute_route = route(die)
    delivery = {die["name"]: compute_route}
    carrier_path = []
    carrier_detail = {}
    if carrier:
        carrier_name, carrier_route = route(carrier)
        delivery[carrier["name"]] = carrier_route
        decl = data["carrier_link"]
        medium = _sku(decl["attachment"], "attachments")
        if medium["kind"] != "hybrid_bond_3d":
            raise ValueError("carrier_link needs a hybrid-bond attachment")
        window = _positive(decl["window_mm2"], "carrier bond window area")
        length = float(decl.get("length_mm", medium.get("reference_route_mm", medium["reach_mm"])))
        if not 0 <= length <= medium["reach_mm"]:
            raise ValueError(f"carrier link length {length:g} mm exceeds {decl['attachment']} reach")
        pitch_mm = medium["pitch_um"] / 1000
        fitted = math.floor(window * medium["data_fraction"] / pitch_mm**2)
        path_peak = min(peak, compute_route["capacity_bytes_per_s"], carrier_route["capacity_bytes_per_s"])
        lanes = min(_port_count(path_peak, medium["gbps_per_lane"]), fitted)
        if lanes < 1:
            raise ValueError(f"carrier bond window of {window:g} mm² cannot fit one payload lane")
        rate = _port_rate(lanes, medium["gbps_per_lane"])
        name = "carrier_bond"
        links[name] = _link(medium, rate, length, lanes)
        if timing:
            bond = links[name]
            apply_phy_timing(bond, decl["attachment"], medium, length, corner=timing)
            missing = tuple(stage for stage in bond.get("timing_unknown", ()) if stage != "phy_clock_handoff")
            bond["timing_unknown"] = (*missing, "carrier_link_clock_handoff")
        for host in (die, carrier):
            _port_geometry(used, medium, host["name"], rate, 1, name, overlap=window)
        carrier_path = [carrier_name, name]
        carrier_detail = {"source": decl.get("source", medium["source"]), "window_mm2": window,
                          "from": carrier["name"], "to": die["name"],
                          "active_lanes": lanes, "capacity_bytes_per_s": rate, "route_mm": length,
                          "pitch_um": medium["pitch_um"], "used_pad_area_mm2": lanes * pitch_mm**2 / medium["data_fraction"]}

    for mem in nonlocal_levels:
        detail = topology[mem["name"]]
        port = [mem["link"]] if mem.get("link") else []
        carrier_attached = detail["host"] != die["name"]
        mem["link"] = port + (carrier_path if carrier_attached else []) + [compute_name]
        if timing:
            mem.setdefault("request_path", list(reversed(mem["link"])))
            dram = mem.get("dram_timing")
            mem.setdefault("controller_pipeline", controller_pipeline(
                timing, detail["attachment"], 1 / dram["clock_ns"] if dram else clock,
                host_clock_ghz=clock, device_links=len(port), dram=bool(dram),
            ))
            detail["request_path"] = mem["request_path"]
            detail["controller_pipeline"] = mem["controller_pipeline"]
        if carrier_attached:
            detail["bond_area_mm2_per_host"] = carrier_detail["used_pad_area_mm2"]
            detail["pad_area_mm2_per_stack"] = carrier_detail["used_pad_area_mm2"]
        detail["delivery"] = ("carrier wire → hybrid bond → compute wire → bank"
                              if carrier_attached else "controller wire → bank")
        detail["controller_path_bytes_per_s"] = min(
            [compute_route["capacity_bytes_per_s"]] +
            ([delivery[carrier["name"]]["capacity_bytes_per_s"], carrier_detail["capacity_bytes_per_s"]]
             if carrier_attached else []))
    return delivery, carrier_detail


def _bandwidth_report(hw, topology, profile, classes):
    peak = profile["ingress"]["peak_bytes_per_s"]
    port = _preferred_weight_port(peak)
    memory = {level.name: level for level in hw.memory}
    for name, detail in topology.items():
        level = memory[name]
        attachment_name = f"{name}_attachment"
        attachment = hw.links.get(attachment_name)
        # Traffic to a reserved staging tier writes and reads at the shared SRAM port.
        stages = [memory[stage].bandwidth_bytes_per_s / 2 for stage in (level.staged_through or ())]
        device = dram_bandwidth(level) if level.dram_timing else None
        if device is not None:
            detail["dram_timing"] = device
            detail["controller_stripe_bytes"] = level.channel_interleave_bytes
        device_stream = (level.bandwidth_bytes_per_s * level.stream_efficiency if device is None
                         else device["effective_bytes_per_s"])
        rates = {"device stream": device_stream,
                 "external attachment": attachment.bandwidth_bytes_per_s if attachment else None,
                 "bank delivery": detail.get("controller_path_bytes_per_s"),
                 "staging read and write": min(stages) if stages else None,
                 "weight register intake": port if name not in classes or "weight" in classes[name] else None}
        active_rates = {key: value for key, value in rates.items() if value is not None}
        binding = min(active_rates, key=lambda key: (active_rates[key], key != "weight register intake"))
        scope = "weight delivery ceiling, all eligible banks occupied" if rates["weight register intake"] is not None else "tier delivery ceiling; weight placement is ineligible"
        detail["bandwidth"] = {"device_peak_bytes_per_s": level.bandwidth_bytes_per_s,
            "device_stream_bytes_per_s": rates["device stream"], "attachment_bytes_per_s": rates["external attachment"],
            "controller_path_bytes_per_s": rates["bank delivery"], "staging_bytes_per_s": rates["staging read and write"],
            "weight_port_bytes_per_s": rates["weight register intake"], "effective_weight_bytes_per_s": active_rates[binding],
            "binding": binding, "scope": scope, "weight_ports_by_format_bytes_per_s": peak,
            "supply_exceeds_weight_ports": (rates["weight register intake"] is not None
                                           and rates["device stream"] > rates["weight register intake"])}


def _provision_read_windows(hw, topology):
    """Reserve enough bytes to cover each installed DRAM port's nominal read round trip."""
    from noblewoods.mappers.base import LevelTraffic, link_path
    from noblewoods.memory_completion import completion, memory_paths

    reservations = defaultdict(float)
    for level in hw.memory:
        if level.technology == "sram" or not level.link:
            continue
        detail = topology[level.name]
        host = detail["host"]
        queue = next((candidate for candidate in hw.memory if candidate.technology == "sram"
                      and topology[candidate.name]["host"] == host and
                      topology[candidate.name]["attachment"] == "on_die"), None)
        if queue is None:
            raise ValueError(f"tier {level.name} needs SRAM on host {host!r} to reserve its controller read window")
        granule = level.access_granularity_bytes
        link_delays = [hw.links[name].latency_ns for name in link_path(level)]
        if not granule or level.latency_ns is None or any(delay is None for delay in link_delays):
            raise ValueError(f"tier {level.name} needs a stated transfer granule and device/route delay for read-window sizing")
        nominal_s = (level.latency_ns + 2 * sum(link_delays)) * NS
        paths = memory_paths(hw, {level.name: {"read window": LevelTraffic(read_bytes=granule)}})
        known_s, _ = completion(paths)
        # Keep the catalog provisioning envelope when the request side is
        # incomplete. A stated controller or request path can raise it.
        round_trip_s = max(nominal_s, known_s)
        count = math.ceil(level.bandwidth_bytes_per_s * round_trip_s / granule)
        amount = count * granule
        reservations[queue.name] += amount
        detail["read_window"] = {
            "buffer_tier": queue.name, "reserved_bytes": amount,
            "transaction_bytes": granule, "minimum_outstanding_transactions": count,
            "nominal_round_trip_s": round_trip_s,
            "known_read_completion_s": known_s,
            "missing": sorted({field for path in paths for field in path.missing}),
            "scope": ("Capacity reservation at installed pin rate, using the larger of the declared path bound "
                      "and the catalog device plus round-trip link envelope. No runtime throttle."),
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
    _keys(thermal, [], ["model", "max_w_per_mm2", "tj_max_c", "ambient_c", "policy", "source", "assumptions"])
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
    return thermal


def compile_fabric(data):
    """Validate physical devices and routes before emitting an evaluator specification."""
    _keys(data, ["format", "name", "logic", "dies", "tiers", "system", "source"],
          ["power_limit_w", "thermal", "cooling", "carrier_link", "classification", "assumptions", "proxy_inputs",
           "timing_pipeline"])
    if data["format"] != FORMAT:
        raise ValueError(f"unsupported fabric format {data['format']!r}")
    from noblewoods.logic import logic_profile

    data = deepcopy(data)
    timing = data.get("timing_pipeline")
    if timing is not None and (not isinstance(timing, str) or timing not in timing_profiles()["router"]["cycles"]):
        raise ValueError("timing_pipeline must be compact or buffered")
    power_limit = data.get("power_limit_w")
    if power_limit is not None and (type(power_limit) not in (int, float) or not 0 < power_limit < math.inf):
        raise ValueError("power_limit_w must be a finite positive number")
    thermal = _thermal_settings(data.get("thermal", {}))
    proxies = _proxy_inputs(data.get("proxy_inputs", {}))
    _keys(data["logic"], ["profile"], ["array_count", "compute_area_budget_mm2", "formats", "source", "assumptions",
                                        "unlisted_fast_state_bytes", "exponential_issue"])
    logic_options = {
        key: data["logic"][key] for key in ("array_count", "compute_area_budget_mm2", "formats", "exponential_issue")
        if key in data["logic"]}
    profile = logic_profile(data["logic"]["profile"], **logic_options)
    dies, compute, carrier = _validate_dies(data)
    layout = catalog()["layout"]
    stitch = data["system"].get("wafer_stitch")
    wafer_grid = None
    if profile.get("requires_region_routing") and not stitch:
        raise ValueError("wafer-scale hardware requires explicit system.wafer_stitch routing")
    if stitch is not None:
        if not profile.get("requires_region_routing") or carrier or data["system"]["ranks_per_package"] != 1:
            raise ValueError("system.wafer_stitch requires one banked wafer die per package and no carrier")
        from noblewoods.wafer import stitch_grid

        wafer_grid = stitch_grid(stitch, compute, layout["reticle_budget_mm2"])
        arrays = _reticle_inventory(profile["array_count"], wafer_grid, "wafer array count")
        if arrays != profile["array_count"]:
            logic_options.pop("compute_area_budget_mm2", None)
            profile = logic_profile(data["logic"]["profile"], **{**logic_options, "array_count": arrays})
        compute["area_mm2"] = wafer_grid["active_area_mm2"]
    if "unlisted_fast_state_bytes" in data["logic"]:
        capacity = data["logic"]["unlisted_fast_state_bytes"]
        if type(capacity) not in (int, float, str) or not 0 <= parse_bytes(capacity) < math.inf:
            raise ValueError("logic.unlisted_fast_state_bytes must be a finite nonnegative byte count")
        size = parse_bytes(capacity)
        profile["unlisted_fast_state_bytes"] = _reticle_inventory(size, wafer_grid, "wafer fast-state bytes") if wafer_grid else size
    if data["logic"].get("source"):
        profile["sources"].append(data["logic"]["source"])
    profile["assumptions"].update(data["logic"].get("assumptions", {}))
    used = defaultdict(lambda: {"edge_ports": [], "bond_windows": [], "on_die_tiers": [],
                                "on_die_mm2": float(), "controller_route_mm2": float()})
    levels, links, topology, classes, auto_classes = [], {}, {}, {}, {}
    for tier in _named(data["tiers"], "memory level").values():
        mem, link, detail = _level(tier, dies, used, timing, profile["compute"][0]["freq_ghz"], wafer_grid)
        levels.append(mem)
        topology[tier["name"]] = detail
        if link:
            links[mem["link"]] = link
        if "classes" in tier:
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

    net_links, system, fabric = _assemble_network(data["system"], dies, used, timing)
    links.update(net_links)
    delivery, carrier_detail = _add_delivery(data, compute, carrier, levels, topology, links, used, profile, timing)
    wafer_stitch = {}
    physical_nodes = []
    if wafer_grid is not None:
        from noblewoods.wafer import compile_stitch

        link, wafer_stitch, physical_nodes = compile_stitch(stitch, compute, profile, topology, levels, wafer_grid)
        if timing:
            router = router_pipeline(timing, profile["compute"][0]["freq_ghz"])
            link["router_pipeline"] = router
            wafer_stitch["router_pipeline"] = router
        links["wafer_stitch"] = link
        used[compute["name"]]["controller_route_mm2"] += wafer_stitch["endpoint_area_mm2_total"]
    interposer = any(link.get("kind") == "interposer_25d" for link in links.values()) or "within" in fabric
    ranks = data["system"]["ranks_per_package"]
    limit = _sku("hbm_interposer", "attachments")["outline_budget_mm2"]
    if interposer:
        device_bound = (max(d["area_mm2"] for d in dies.values()) + sum(
            port["outside_area_mm2"] for resources in used.values() for port in resources["edge_ports"]))
        if device_bound * ranks > limit:
            raise ValueError(f"interposer needs at least {device_bound * ranks:.1f} mm² before gaps; "
                             f"the reference interposer budget is {limit:g} mm²")

    edge_sides = {}
    for die in dies.values():
        resources = used[die["name"]]
        edge_fraction = float(die.get("edge_fraction", layout["edge_fraction"]))
        bond_fraction = float(die.get("bond_fraction", layout["maximum_bond_fraction"]))
        if not 0 < edge_fraction <= 1 or not 0 < bond_fraction <= 1:
            raise ValueError("edge_fraction and bond_fraction must be in (0, 1]")
        width = wafer_grid["outer_straight_edge_mm"] if wafer_grid else math.sqrt(die["area_mm2"])
        edges = _layout_edges(die["name"], width, edge_fraction, resources["edge_ports"],
                              layout["interposer_device_clearance_mm"])
        edge_sides[die["name"]] = edges
        bond = _layout_bonds(die["name"], die["area_mm2"], bond_fraction, resources["bond_windows"],
                             layout["bond_edge_keepout_mm"])
        if resources["on_die_mm2"] > die["area_mm2"]:
            raise ValueError(f"{die['name']}: SRAM consumes more area than the die: {resources['on_die_mm2']:.1f} mm² "
                             f"for {', '.join(resources['on_die_tiers'])}, {die['area_mm2']:.1f} mm² available")
        logic_area = profile["logic_area_estimate_mm2"] if die["role"] == "logic" else float()
        used_area = resources["on_die_mm2"] + resources["controller_route_mm2"] + logic_area
        if used_area > die["area_mm2"]:
            raise ValueError(f"{die['name']} needs {used_area:.1f} mm² for compute, SRAM and controller routing, "
                             f"only {die['area_mm2']:.1f} mm² available")
        edge_total = sum(port["mm"] for ports in edges.values() for port in ports)
        die["placement_budget"] = dict(resources, edge_used_mm=edge_total,
                                        edge_available_mm=sum(width * edge_fraction for _ in edges),
                                        sides=edges, bond_available_mm2=bond, die_used_mm2=used_area,
                                        source=layout["source"])
    if interposer:
        outline = _outline_area(dies, edge_sides, ranks)
        if outline > limit:
            raise ValueError(f"interposer placement envelope needs {outline:.1f} mm², only {limit:g} mm² available")
    else:
        outline = None

    footprint = max(d["area_mm2"] for d in dies.values())
    package_kind = ("3d" if carrier or any(m["location"] == "stacked_3d" for m in levels) else
                    "2.5d" if interposer else "2d")
    meta = {
        "fabric": {"logic": {k: v for k, v in profile.items() if k != "compute"}, "dies": list(dies.values()),
                   "memory": topology, "networks": fabric, "ranks_per_package": ranks,
                   "packages": data["system"]["packages"], "interposer_outline_mm2": outline,
                   "controller_routes": delivery, "carrier_link": carrier_detail,
                   "wafer_stitch": wafer_stitch, "physical_nodes": physical_nodes,
                   "timing_pipeline": timing,
                   "classification": data.get("classification", "reference"), "source": data["source"]},
        "residency": {"allowed_classes": classes, "auto_classes": auto_classes, "bank_stripe_bytes": {
            name: detail["bank_stripe_bytes"] for name, detail in topology.items() if detail["bank_stripe_bytes"]},
            "bank_regions": {name: detail["bank_regions"] for name, detail in topology.items()
                             if detail["bank_regions"]}},
        "thermal_attribution": {"link_die_fraction": layout["external_link_on_die_fraction"], "source": layout["source"],
                                "assumptions": {"link_die_fraction": layout["assumptions"]["external_link_on_die_fraction"]}},
    }
    if proxies:
        meta["fabric"]["proxy_inputs"] = proxies
    if len(fabric) > 1:
        from noblewoods.fabric_collectives import register

        register()
        meta["backends"] = {"collective": "fabric_hierarchy"}
        within_link = links["fabric_within"]
        system["collective_hierarchy"] = {
            "ranks_per_package": ranks, "within": {**fabric["within"], "link_bandwidth_bytes_per_s": (
                _port_rate(within_link["lanes"], within_link["lane_rate_gbps"])),
                "latency_us": within_link["latency_ns"] / 1000,
                "energy_pj_per_bit": within_link["energy_pj_per_bit"]},
        }
    cooling = data.get("cooling", {})
    _keys(cooling, [], ["cooler", "thermal_stack"])
    raw = {
        "name": data["name"], "tech": td.SILICON_TECH, "compute": profile["compute"],
        "memory": levels, "links": links, "system": system,
        "package": {"kind": package_kind, "area_mm2": footprint, "power_limit_w": power_limit,
                    **cooling, "source": data["source"], "assumptions": data.get("assumptions", {})},
        "thermal": thermal,
        "fusion": load_yaml(HW_DIR.parent / "fabric" / "execution.yaml")["fusion"],
        "meta": meta,
    }
    hw = hardware_from_dict(raw)
    _bandwidth_report(hw, topology, profile, classes)
    _provision_read_windows(hw, topology)
    return hw


def explain_fabric(data):
    hardware = compile_fabric(data)
    return {"fabric": hardware.meta["fabric"], "memory": [asdict(level) for level in hardware.memory],
            "links": {name: asdict(link) for name, link in hardware.links.items()}}



def override_fabric(data, overrides):
    """Change existing design inputs, then let the physical compiler revalidate."""
    from noblewoods.evaluate import _coerce

    result = deepcopy(data)
    for path, value in overrides.items():
        components = path.split(".")
        parent = result
        for component in components[:-1]:
            if isinstance(parent, list):
                parent = next((entry for entry in parent if entry["name"] == component), None)
            else:
                parent = parent.get(component)
            if parent is None:
                raise ValueError(f"unknown fabric input {path!r}")
        key = components[-1]
        if not isinstance(parent, dict) or key not in parent or key in {"source", "name", "format"}:
            raise ValueError(f"unknown fabric input {path!r}; change technology or geometry inputs, not derived rates")
        parent[key] = _coerce(value)
    return result
