"""Physical clock groups and serialized, flow-controlled word handoffs."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from math import ceil, isfinite
from sys import float_info

from noblewoods._resources import resource_path
from noblewoods.dram_timing import is_dram_attachment, memory_access_directions
from noblewoods.ir import FORMAT_BITS
from noblewoods.mappers.base import MATRIX_KINDS, VECTOR_KINDS, link_path, stages_tensor

_FIELD = "hardware.clock_domains"
_HZ = 1e9
_PS = 1e-12
_BITS = 8
_NOMINAL_FACTOR = 1.0
_SYNCHRONIZER_STAGES = 2
_HANDOFF_CYCLES = _SYNCHRONIZER_STAGES + 1
_HANDOFF_DIRECTIONS = ("send", "receive")
COMPONENT_PREFIX = "clock crossing "
_SOURCE = ("Nangate45 mapped word handoff with gate-level switching activity. "
           "data/openroad/nangate45_clock_handoff.json")
ESTIMATE_SCOPE = ("Pre-layout Nangate45 clock handoff estimate. Routed skew, clock distribution and "
                  "metastability reliability are unqualified.")
BUS_SERVICE_SCOPE = ("Register latency and wire capacity are priced. Sustained unequal-clock control "
                     "service is unknown.")


@lru_cache
def _characterization():
    return json.loads(resource_path("data", "openroad", "nangate45_clock_handoff.json").read_text())



@dataclass(frozen=True)
class Clock:
    domain: str
    ghz: float
    ceiling: float
    source: str


@dataclass(frozen=True)
class Bridge:
    endpoints: tuple[str, str]
    word_bytes: int
    parallel_words: int
    area_mm2: float
    leakage_w: float
    idle_clock_w: float
    send_pj: float
    source_ghz: float
    destination_ghz: float
    host: str | None = None
    on_logic_die: bool = True
    instances: int = 1
    directions_per_instance: int = len(_HANDOFF_DIRECTIONS)

    @property
    def width_extrapolated(self):
        return self.word_bytes * _BITS > _characterization()["points"][-1]["bits"]

    def seconds(self, source_factor=_NOMINAL_FACTOR, destination_factor=_NOMINAL_FACTOR):
        # Each side resynchronizes the toggle over two edges. The next
        # edge captures the word or permits the next launch.
        return _HANDOFF_CYCLES * (1 / (self.source_ghz * source_factor)
                                  + 1 / (self.destination_ghz * destination_factor)) / _HZ


def clock_mode(definition):
    if "clock_domains" not in definition:
        return "independent"
    raw = definition["clock_domains"]
    _mapping(raw, _FIELD, {"mode", "domains"})
    mode = raw.get("mode", "independent")
    if mode not in ("independent", "shared"):
        raise ValueError(f"{_FIELD}.mode: choose independent or shared")
    if mode == "shared" and "domains" in raw:
        raise ValueError(f"{_FIELD}.domains: named domains require independent mode")
    return mode


def configure_profile_clocks(profile, definition, *, technology):
    """Select the routing target before physical wire sizing."""
    units = [unit for unit in profile["compute"] if unit.get("freq_ghz")]
    if not units:
        return
    shared = clock_mode(definition) == "shared"
    target = min(unit["freq_ghz"] for unit in units)
    if not shared:
        from noblewoods.presets.tile_derivations import SILICON_TECH
        from silicon.tech import load_tech

        # Wire sizing uses the process card and each route's own assessed
        # signaling rate, independent of the matrix and vector clocks.
        if technology == SILICON_TECH:
            profile["routing_clock_ghz"] = load_tech(technology).timing.clock_ghz
        return
    for unit in units:
        nominal = unit["freq_ghz"]
        if target == nominal:
            continue
        scale = target / nominal
        unit["freq_ghz"] = target
        if unit.get("operand_ingress_bytes_per_s") is not None:
            unit["operand_ingress_bytes_per_s"] *= scale
        if unit is profile["compute"][0]:
            for field in ("peak_bytes_per_s", "per_array_bytes_per_s"):
                rates = profile["ingress"].get(field, {})
                profile["ingress"][field] = {name: rate * scale for name, rate in rates.items()}
            profile["peak_macs_per_s"] = {name: rate * scale for name, rate in profile["peak_macs_per_s"].items()}
        issue = profile.get("exponential_issue")
        if issue and issue["unit"] == unit["name"]:
            issue["clock_ghz"] = target
            issue["operations_per_s_per_rank"] *= scale


def routing_clock(profile):
    return profile.get("routing_clock_ghz", profile["compute"][0]["freq_ghz"])


def _macro_controller(tier, detail):
    timing = tier.controller_pipeline
    return (timing and tier.kind != "cache" and detail.get("bank_regions") and not timing["request_cycles"]
            and not timing["response_cycles"] and not timing.get("memory_side_links"))


@lru_cache
def _sram_ceiling():
    from noblewoods.backends import openram
    from noblewoods.presets import tile_derivations as td

    words = int(td.SRAM_MACRO_KB * 1024 * _BITS / td.SRAM_WORD_BITS)
    return openram.macro(td.OPENRAM_TECH, words, td.SRAM_WORD_BITS, 1, "1rw")["max_freq_ghz"]


def _placed_handoff(hw, name):
    if "_clock_bus_handoffs" in hw.meta:
        return hw.meta["_clock_bus_handoffs"].get(name)
    branches = hw.meta.get("floorplan_branches", {}).get(name, ())
    planes = [plane for branch in branches for source in branch.get("sources", (branch,))
              for plane in source.get("planes", (source,)) if plane["lane_count"]]
    if not planes or any("clock_crossing" not in plane for plane in planes):
        return None
    records = [plane["clock_crossing"] for plane in planes]
    first = records[0]
    if any((record["core_clock_ghz"], record["bus_clock_ghz"]) !=
           (first["core_clock_ghz"], first["bus_clock_ghz"]) for record in records):
        raise ValueError(f"{_FIELD}: links.{name} has inconsistent clocks across its installed bus stripes")
    return first


def _bus_ports(name):
    return f"port:{name}:device", f"port:{name}:bank"


def _clockable(hw):
    from noblewoods.presets import tile_derivations

    for unit in hw.compute:
        if not unit.freq_ghz:
            continue
        yield f"compute:{unit.name}", (unit.freq_ghz, unit.rate_ceiling_ghz or unit.freq_ghz, unit.source)
    for tier in hw.memory:
        detail = hw.meta.get("fabric", {}).get("memory", {}).get(tier.name, {})
        if detail.get("bank_regions") and tier.kind != "cache":
            clock = tile_derivations.SRAM_CLOCK_GHZ
            yield f"memory:{tier.name}", (clock, _sram_ceiling(), tier.source)
        if tier.dram_timing:
            record = tier.dram_timing
            clock = 1 / record["clock_ns"]
            yield f"device:{tier.name}", (clock, clock, tier.source)
        if tier.controller_pipeline:
            record = tier.controller_pipeline
            ceiling = _sram_ceiling() if _macro_controller(tier, detail) else record["clock_ghz"]
            yield f"controller:{tier.name}", (record["clock_ghz"], ceiling, record["source"])
    for link in hw.links.values():
        if handoff := _placed_handoff(hw, link.name):
            core = handoff["core_clock_ghz"]
            for resource in _bus_ports(link.name):
                yield resource, (core, core, handoff["source"])
        clock = link.transfer_clock_ghz or (link.derived_from or {}).get("clock_ghz")
        if clock:
            yield f"link:{link.name}", (clock, clock, link.source)
        if link.router_pipeline:
            record = link.router_pipeline
            yield f"router:{link.name}", (record["clock_ghz"], record["clock_ghz"], record["source"])


def _mapping(raw, field, allowed):
    if not isinstance(raw, dict):
        raise ValueError(f"{field}: expected a mapping")
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"{field}: unexpected field {sorted(unknown, key=str)[0]!r}")


def _select(raw, available):
    _mapping(raw, _FIELD, {"mode", "domains"})
    groups = raw.get("domains", {})
    if not isinstance(groups, dict):
        raise ValueError(f"{_FIELD}.domains: expected a mapping of domain names")
    result = {}
    for name, record in groups.items():
        field = f"{_FIELD}.domains.{name}"
        if not isinstance(name, str) or not name.strip() or name.startswith("@"):
            raise ValueError(f"{field}: give a nonempty domain name without a leading @")
        _mapping(record, field, {"members", "clock_ghz"})
        members = record.get("members")
        if (not isinstance(members, list) or not members or any(
                not isinstance(member, str) or member not in available for member in members)):
            raise ValueError(f"{field}.members: give a nonempty list of clocked resources from {sorted(available)}")
        ceiling = min(available[member][1] for member in members)
        ghz = record.get("clock_ghz", ceiling)
        if not representable_clock(ghz) or ghz > ceiling:
            raise ValueError(f"{field}.clock_ghz: expected a positive GHz number at or below {ceiling:g}")
        for member in members:
            if member in result:
                raise ValueError(f"{field}.members: {member!r} already belongs to {result[member].domain!r}")
            _, cap, source = available[member]
            result[member] = Clock(name, ghz, cap, source or "Declared execution or port contract.")
    for member, (_, cap, source) in available.items():
        result.setdefault(member, Clock("@" + member, cap, cap, source or "Declared execution or port contract."))
    return result


def representable_clock(ghz):
    # Retain headroom for conversion, throttling and a full word handshake.
    return type(ghz) in (int, float) and 0 < ghz <= float_info.max and isfinite(_HZ / ghz)


def cell_clock_limit_ghz():
    record = _characterization()
    slack_ns = min(point["busy"]["setup_slack_ns"] for point in record["points"])
    # Each path's effective period is at most the largest applied constraint.
    # Subtracting the smallest reported slack bounds the longest mapped path.
    return 1 / (max(record["setup_constraints_ns"]) - slack_ns)


def validate_handoff_clock(ghz, field, *, protocol=False):
    if not representable_clock(ghz):
        raise ValueError(f"{field}: give a positive GHz clock with a finite, representable period")
    ceiling = cell_clock_limit_ghz()
    if ghz > ceiling and not protocol:
        raise ValueError(f"{field}: {ghz:g} GHz exceeds the mapped handoff timing limit of {ceiling:g} GHz")


def _macro_domains(hw, clocks):
    topology = hw.meta.get("fabric", {}).get("memory", {})
    for tier in hw.memory:
        if not _macro_controller(tier, topology.get(tier.name, {})):
            continue
        port, control = f"memory:{tier.name}", f"controller:{tier.name}"
        if clocks[port].domain == clocks[control].domain:
            continue
        explicit_port = not clocks[port].domain.startswith("@")
        explicit_control = not clocks[control].domain.startswith("@")
        if explicit_port and explicit_control:
            raise ValueError(f"{_FIELD}: {port} and {control} describe one synchronous macro interface")
        owner, member = (control, port) if explicit_control else (port, control)
        clocks[member] = replace(clocks[member], domain=clocks[owner].domain, ghz=clocks[owner].ghz)
    return clocks


def _placement_domains(hw, clocks):
    core = _transport_endpoint(hw)
    if core not in clocks:
        return clocks
    for name in hw.meta.get("floorplan_branches", {}):
        for resource in _bus_ports(name):
            if resource in clocks and clocks[resource].domain.startswith("@"):
                clock = clocks[resource]
                if clock.ghz == clocks[core].ghz:
                    clocks[resource] = replace(clock, domain=clocks[core].domain)
    return clocks


def _stages(hw, tier, *, command=False):
    """Device to consumer. A controller splits the device-side and host-side links."""
    data = link_path(tier)
    links = tuple(reversed(tier.request_path)) if command and tier.request_path is not None else data
    controller = tier.controller_pipeline
    boundary = controller.get("memory_side_links", len(links)) if controller else len(links)
    stages = [(f"device:{tier.name}" if tier.dram_timing else f"memory:{tier.name}", None)]
    for index in range(len(links) + 1):
        if controller and index == boundary:
            device_side = boundary - 1 if boundary else None
            stages.append((f"controller:{tier.name}", device_side))
        if index < len(links):
            name = links[index]
            if _placed_handoff(hw, name):
                device_port, bank_port = _bus_ports(name)
                stages.extend(((device_port, index), (f"link:{name}", index), (bank_port, index)))
            else:
                stages.append((f"link:{name}", index))
            stages.append((f"router:{name}", index))
    return stages


def _pairs(stages, clocks):
    previous = None
    for resource, index in stages:
        if resource not in clocks:
            continue
        if previous is not None and clocks[previous].domain != clocks[resource].domain:
            yield tuple(sorted((previous, resource))), index
        previous = resource


def _network_stages(hw, name):
    link = hw.links.get(name)
    if link is None:
        return ()
    # The network endpoint is where traffic transitions to the registered
    # router or conductor. Passive media never create a clock boundary.
    stages = [(f"link:{name}", None), (f"router:{name}", None)]
    if _placed_handoff(hw, name):
        stages.insert(1, (_bus_ports(name)[1], None))
    return (*stages, (_transport_endpoint(hw), None))


def _transport_endpoint(hw):
    # The physical fabric and endpoint adapters terminate at the bank port.
    # Use the same inventory used by the compiler to place that port.
    return f"compute:{hw.compute[0].name}" if hw.compute else None


def _access_granule(tier):
    if tier.access_granularity_bytes is None and tier.dram_timing:
        return tier.dram_timing["organization"]["burst_bytes"]
    return tier.access_granularity_bytes


def _reserve_word(widths, tier, pair):
    field = f"hardware.memory.{tier.name}.access_granularity_bytes"
    width = _access_granule(tier)
    if type(width) not in (int, float) or not 0 < width < float("inf") or int(width) != width:
        raise ValueError(f"{field}: give a positive whole transfer word size for clock crossing")
    widths[pair] = max(int(width), widths.get(pair, 0))


def _paid_bus(hw, pair, clocks):
    for resource, neighbor in (pair, pair[::-1]):
        if not resource.startswith("link:"):
            continue
        name = resource.split(":", 1)[1]
        if neighbor not in _bus_ports(name):
            continue
        record = _placed_handoff(hw, name)
        if record and record["core_clock_ghz"] == clocks[neighbor].ghz and record["bus_clock_ghz"] == clocks[resource].ghz:
            return True
    return False


def _declared_controller_handoff(tier, stages, clocks):
    """A declared host protocol already occupies the direct controller edge."""
    if not (tier.controller_pipeline or {}).get("clock_crossing"):
        return None
    controller = f"controller:{tier.name}"
    ports = [resource for resource, _ in stages if resource in clocks]
    for source, target in zip(ports, ports[1:]):
        if source == controller:
            return tuple(sorted((source, target)))
    return None


def _memory_crossings(hw, tier, route, clocks):
    fifo = _declared_controller_handoff(tier, route, clocks)
    return ((pair, index) for pair, index in _pairs(route, clocks)
            if pair != fifo and not _paid_bus(hw, pair, clocks))


def _staging_route(hw, tier, stage):
    source_links, stage_links = link_path(tier), link_path(stage)
    cut = len(source_links)
    if hw.capabilities.directional_serial_links and stage_links:
        if source_links[-len(stage_links):] == stage_links:
            cut -= len(stage_links)
    upstream = tuple(stage_info for stage_info in _stages(hw, tier)
                     if stage_info[1] is None or stage_info[1] < cut)
    stage_port = tuple((resource, None) for resource, index in reversed(_stages(hw, stage))
                       if cut == len(source_links) or index is None
                       or resource.startswith(("memory:", "controller:")))
    return (*upstream, *stage_port)


def _parallelism(hw, pair, width, available):
    from noblewoods.mappers.base import level_bandwidth, level_by_name

    ports = []
    for endpoint in pair:
        kind, _, name = endpoint.partition(":")
        if kind == "compute":
            unit = hw.unit(name)
            intake = unit.operand_ingress_bytes_per_s
            if intake is None and unit.kind in MATRIX_KINDS and endpoint == _transport_endpoint(hw):
                peak = hw.meta.get("fabric", {}).get("logic", {}).get("ingress", {}).get("peak_bytes_per_s", {})
                intake = max(peak.values(), default=float())
            clock = available[endpoint][0]
            ports.append(max(unit.count, int(intake / (width * clock * _HZ))) if intake else unit.count)
        elif kind in {"memory", "controller", "device"}:
            level = level_by_name(hw, name)
            clock = available[endpoint][0]
            ports.append(max(1, int(level_bandwidth(hw, level) / (width * clock * _HZ))))
        elif kind in {"link", "router", "port"}:
            clock = available[endpoint][0]
            link = hw.link(name.rsplit(":", 1)[0] if kind == "port" else name)
            ports.append(max(1, int(link.bandwidth_bytes_per_s / (width * clock * _HZ))))
    return min(ports)


def _bridges(hw, clocks, available, explicit):
    widths = {}
    levels = {tier.name: tier for tier in hw.memory}
    cores = [(f"compute:{unit.name}", None) for unit in hw.compute]
    for tier in hw.memory:
        ports = [core for core in cores if tier.owner is None or core[0] == f"compute:{tier.owner}"]
        chain = (tier, *(levels[name] for name in tier.staged_through or ()))
        for source, target in zip(chain, chain[1:]):
            for pair, _ in _memory_crossings(hw, source, _staging_route(hw, source, target), clocks):
                _reserve_word(widths, source, pair)
        for stages in (_stages(hw, tier), _stages(hw, tier, command=True)):
            for core in ports or [(None, None)]:
                for pair, _ in _memory_crossings(hw, tier, (*stages, core), clocks):
                    _reserve_word(widths, tier, pair)

    fusion = hw.fusion.patterns and "none" not in hw.fusion.patterns
    if fusion:
        from noblewoods.evaluate import local_level

        fusion = not any(resource in clocks for resource, _ in _stages(hw, local_level(hw)))
    for index, source in enumerate(hw.compute):
        for other in range(index + 1, len(cores)):
            target = hw.compute[other]
            split_issue = (source.kind in VECTOR_KINDS and target.kind in VECTOR_KINDS
                           and source.vector_rates.keys() != target.vector_rates.keys())
            if not fusion and not split_issue:
                continue
            for pair, _ in _pairs((cores[index], cores[other]), clocks):
                widths[pair] = ceil(max(FORMAT_BITS.values()) / _BITS)

    network_names = {hw.system.interconnect.link}
    within = hw.system.collective_hierarchy.get("within", {})
    network_names.add(within.get("link"))
    stitched = hw.meta.get("fabric", {}).get("wafer_stitch")
    if stitched:
        network_names.add("wafer_stitch")
    for name in sorted(network_names - {None}):
        link = hw.links.get(name)
        for pair, _ in _pairs(_network_stages(hw, name), clocks):
            if _paid_bus(hw, pair, clocks):
                continue
            # A network endpoint registers the installed parallel word. Its
            # bit width comes from the payload lanes, including wire encoding.
            width = ceil(link.lanes / link.wires_per_bit / _BITS) if link.lanes and link.wires_per_bit else 0
            if not width:
                raise ValueError(f"{_FIELD}: links.{name} needs installed payload lanes for its handoff")
            widths[pair] = max(width, widths.get(pair, 0))
    installed = hw.meta.get("fabric", {})
    for pair in widths:
        for endpoint in pair:
            # Compiled device and PHY rates describe protocol cadence. Report
            # crossings above the cell evidence as unqualified estimates.
            kind = endpoint.partition(":")[0]
            protocol = endpoint not in explicit and (kind == "device" or
                       (bool(installed) and kind in {"controller", "link", "router", "port"}))
            validate_handoff_clock(clocks[endpoint].ghz, explicit.get(endpoint, _clock_field(endpoint)),
                                   protocol=protocol)
    bridges = {}
    for pair, width in widths.items():
        parallel = _parallelism(hw, pair, width, available)
        bridge = sized_handoff(pair, width, parallel, *(clocks[endpoint].ghz for endpoint in pair))
        if stitched and f"router:wafer_stitch" in pair:
            wire = "link:wafer_stitch" in pair
            factor = stitched["directed_links"] if wire else len(stitched["reticles"])
            if not wire:
                parallel = min(parallel, max(1, ceil(parallel / factor)))
                bridge = sized_handoff(pair, width, parallel, *(clocks[endpoint].ghz for endpoint in pair))
            bridge = replace(bridge, instances=2 * factor if wire else factor, directions_per_instance=1 if wire else 2,
                             area_mm2=bridge.area_mm2 * factor, leakage_w=bridge.leakage_w * factor,
                             idle_clock_w=bridge.idle_clock_w * factor)
        bridges[pair] = bridge
    return bridges


def sized_handoff(pair, width, parallel, *ghz):
    """Characterize installed word storage, active switching and clock service."""
    record = _characterization()
    lower, upper = record["points"]
    reference_clock_sum = sum(1 / (2 * ps * _PS * _HZ) for ps in record["clock_half_periods_ps"])
    scale = (width * _BITS - lower["bits"]) / (upper["bits"] - lower["bits"])

    def interpolate(lo, hi):
        return lo + (hi - lo) * scale

    # Both directional signal paths are present; one switches per word.
    directions = len(_HANDOFF_DIRECTIONS)
    area = directions * interpolate(lower["area_um2"], upper["area_um2"]) / 1e6
    leak = directions * interpolate(lower["busy"]["leakage_w"], upper["busy"]["leakage_w"])
    idle = (directions * interpolate(lower["idle"]["dynamic_w"], upper["idle"]["dynamic_w"])
            * sum(ghz) / reference_clock_sum)
    energy = interpolate(lower["incremental_pj_per_word"], upper["incremental_pj_per_word"])
    return Bridge(pair, width, parallel, area * parallel, leak * parallel, idle * parallel, energy, *ghz)


def adapter_handoffs(hw, adapter, remote_clock, *, remote_protocol=False):
    clocks = hw.meta.get("_clock_domains")
    core = _transport_endpoint(hw)
    if not clocks or not adapter.lane_count or core not in clocks:
        return ()
    port = f"adapter:{adapter.name}"
    width = ceil(adapter.lane_count / _BITS)
    stages = [(core, clocks[core].ghz), (port, adapter.clock_ghz)]
    if remote_clock is not None:
        stages.append((f"link:{adapter.name}", remote_clock))
    for endpoint, ghz in stages:
        external = endpoint.startswith("link:")
        validate_handoff_clock(ghz, f"links.{adapter.name}.transfer_clock_ghz" if external else _clock_field(endpoint),
                               protocol=external and remote_protocol)
    return tuple(sized_handoff((source, target), width, 1, source_ghz, target_ghz)
                 for (source, source_ghz), (target, target_ghz) in zip(stages, stages[1:]))



def _clock_field(resource):
    kind, _, name = resource.partition(":")
    return {
        "compute": f"hardware.compute.{name}.freq_ghz",
        "controller": f"hardware.memory.{name}.controller_pipeline.clock_ghz",
        "link": f"hardware.links.{name}.transfer_clock_ghz",
        "router": f"hardware.links.{name}.router_pipeline.clock_ghz",
        "adapter": f"links.{name}.adapter.clock_ghz",
    }.get(kind, f"{_FIELD}.{resource}")


def _asserted_clocks(clocks, assertions, explicit):
    # The shared assertion resolver has already parsed units and scope and
    # produced its receipt. Preserve that operating value when a group is sized.
    targets = {}
    for resource, clock in clocks.items():
        kind, _, name = resource.partition(":")
        field = {
            "compute": f"compute.{name}.freq_ghz",
            "controller": f"memory.{name}.controller_pipeline.clock_ghz",
            "link": f"links.{name}.transfer_clock_ghz",
            "router": f"links.{name}.router_pipeline.clock_ghz",
        }.get(kind)
        for path, row in assertions.receipts.items():
            if field is None:
                continue
            if row["field"] == field:
                frequency = row["value"]
            elif field.endswith("_pipeline.clock_ghz") and row["field"] == field.removesuffix(".clock_ghz"):
                frequency = row["value"]["clock_ghz"]
            else:
                continue
            chosen = targets.setdefault(clock.domain, frequency)
            if (chosen != frequency or not representable_clock(frequency) or frequency > clock.ceiling
                    or (resource in explicit and frequency != clock.ghz)):
                raise ValueError(f"asserted.{path}: frequency conflicts with the physical clock domain ceiling")
    for resource, clock in clocks.items():
        if clock.domain in targets:
            frequency = targets[clock.domain]
            if frequency > clock.ceiling or (resource in explicit and frequency != clock.ghz):
                raise ValueError(f"{_FIELD}: {resource} cannot serve the asserted {frequency:g} GHz domain")
            explicit.setdefault(resource, _clock_field(resource))
            clocks[resource] = replace(clock, ghz=frequency)
    return clocks


def _handoff_technology(hw, explicit):
    from silicon.tech import load_tech

    try:
        tech = load_tech(hw.tech)
        ff = tech.circuit("boundary_ff")
        record = _characterization()
        if ff.get("cell") == "DFF_X1" and tech.vdd_nom == record["vdd"] and tech.node_nm == record["node_nm"]:
            return tech
        reason = "requires the characterized Nangate45 library and voltage"
    except (KeyError, OSError, ValueError) as exc:
        reason = str(exc)
    if explicit:
        raise ValueError(f"{_FIELD}: clock handoffs unavailable for {hw.tech!r}: {reason}")
    return None


_RUNTIME_FIELDS = ("_clock_domains", "_clock_bridges", "_clock_bus_handoffs", "_clock_logic_domains")


def strip_clock_runtime(meta):
    for key in _RUNTIME_FIELDS:
        meta.pop(key, None)


def load_clock_domains(hw, definition, *, assertions=None, serving=False, pool=None):
    """Restore a compiled export without reapplying its operating-point scaling."""
    source = hw.meta.get("_clock_definition")
    if "_clock_definition" not in hw.meta:
        return apply_clock_domains(hw, definition, assertions=assertions)
    if not isinstance(source, dict):
        raise ValueError(f"{_FIELD}: hardware.meta._clock_definition must be a mapping")
    source_meta = source.get("meta", {})
    if not isinstance(source_meta, dict):
        raise ValueError(f"{_FIELD}: hardware.meta._clock_definition.meta must be a mapping")
    if ("_clock_definition" in source_meta
            or "clock_domains" in definition or assertions is not None):
        raise ValueError(f"{_FIELD}: invalid clock source in compiled hardware")
    from noblewoods.spec import hardware_from_dict

    installed = hardware_from_dict(source, serving=serving, pool=pool)
    if not installed.meta.get("_clock_domains") or installed.tech != hw.tech:
        raise ValueError(f"{_FIELD}: compiled hardware needs a matching characterized clock source")

    for section, before, after, fields in (
        ("compute", installed.compute, hw.compute,
         ("kind", "count", "freq_ghz", "rate_ceiling_ghz", "operand_ingress_bytes_per_s", "vector_rates")),
        ("memory", installed.memory, hw.memory,
         ("link", "request_path", "owner", "scope", "location", "controller_pipeline", "access_granularity_bytes",
          "bandwidth_bytes_per_s", "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s",
          "shared_ceiling_bytes_per_s", "dram_timing", "staged_through")),
        ("links", tuple(installed.links.values()), tuple(hw.links.values()),
         ("kind", "lanes", "wires_per_bit", "lane_rate_gbps", "transfer_clock_ghz", "router_pipeline")),
    ):
        if tuple(item.name for item in before) != tuple(item.name for item in after):
            raise ValueError(f"hardware.{section}: compiled clock ports changed. Amend the source and recompile.")
        for original, loaded in zip(before, after):
            for field in fields:
                if getattr(original, field) != getattr(loaded, field):
                    raise ValueError(f"hardware.{section}.{loaded.name}.{field}: compiled clock topology changed. "
                                     "Amend the source and recompile.")
    for field, before, after in (
        ("fusion.patterns", installed.fusion.patterns, hw.fusion.patterns),
        ("system.interconnect.link", installed.system.interconnect.link, hw.system.interconnect.link),
        ("system.collective_hierarchy.within.link", installed.system.collective_hierarchy.get("within", {}).get("link"),
         hw.system.collective_hierarchy.get("within", {}).get("link")),
    ):
        if before != after:
            raise ValueError(f"hardware.{field}: compiled clock ports changed. Amend the source and recompile.")
    meta = dict(hw.meta)
    strip_clock_runtime(meta)
    meta.update({key: installed.meta[key] for key in _RUNTIME_FIELDS if key in installed.meta})
    return replace(hw, meta=meta)


def apply_clock_domains(hw, definition, *, assertions=None):
    """Resolve the common clock declaration after hardware compilation."""
    if clock_mode(definition) == "shared":
        return replace(hw, meta={**hw.meta, "_shared_clock_mode": True})
    tech = _handoff_technology(hw, "clock_domains" in definition)
    if tech is None:
        # Contracts lacking a characterized implementation retain their existing scope.
        return hw
    buses = {name: handoff for name in hw.meta.get("floorplan_branches", {})
             if (handoff := _placed_handoff(hw, name))}
    if buses:
        hw = replace(hw, meta={**hw.meta, "_clock_bus_handoffs": buses})
    available = dict(_clockable(hw))
    if not available:
        if "clock_domains" in definition:
            raise ValueError(f"{_FIELD}: no characterized or stated clock ceilings")
        return hw
    raw = definition.get("clock_domains", {})
    clocks = _macro_domains(hw, _select(raw, available))
    explicit = {member: f"{_FIELD}.domains.{name}.clock_ghz" for name, entry in raw.get("domains", {}).items()
                if "clock_ghz" in entry for member in entry["members"]}
    if assertions:
        clocks = _asserted_clocks(clocks, assertions, explicit)
    for tier in definition.get("tiers", ()):
        if "controller_pipeline" in tier:
            explicit.setdefault(f"controller:{tier['name']}",
                                f"hardware.tiers.{tier['name']}.controller_pipeline.clock_ghz")
    for role, network in definition.get("system", {}).items():
        if isinstance(network, dict) and "transfer_clock_ghz" in network:
            explicit.setdefault(f"link:fabric_{role}", f"hardware.system.{role}.transfer_clock_ghz")
    clocks = _placement_domains(hw, clocks)
    tagged_array_clocks = {f"controller:{tier['name']}": tier["arrays"]["clock_ghz"]
                           for tier in definition.get("tiers", ()) if tier.get("kind") == "cache"}
    for resource, clock in clocks.items():
        if not representable_clock(clock.ghz):
            raise ValueError(f"{_clock_field(resource)}: give a positive GHz clock with a finite period")
        if resource.startswith(("device:", "port:")) and clock.ghz != available[resource][0]:
            raise ValueError(f"{_FIELD}: {resource} clock is fixed by its device or placement timing contract")
        if resource in tagged_array_clocks and clock.ghz != tagged_array_clocks[resource]:
            field = explicit.get(resource, _clock_field(resource))
            raise ValueError(f"{field}: {resource} must match the characterized tagged array. "
                             "Set hardware.tiers[].arrays.clock_ghz to change array service.")
    scale = {name: clock.ghz / available[name][0] for name, clock in clocks.items()}
    asserted_fields = {row["field"] for row in assertions.receipts.values()} if assertions else set()
    cores = []
    for unit in hw.compute:
        factor = scale.get(f"compute:{unit.name}", _NOMINAL_FACTOR)
        cores.append(unit if factor == 1 else replace(
            unit, freq_ghz=clocks[f"compute:{unit.name}"].ghz,
            operand_ingress_bytes_per_s=(
                unit.operand_ingress_bytes_per_s if unit.operand_ingress_bytes_per_s is None
                or f"compute.{unit.name}.operand_ingress_bytes_per_s" in asserted_fields
                else unit.operand_ingress_bytes_per_s * factor)))
    levels = []
    for tier in hw.memory:
        memory_key = f"memory:{tier.name}"
        factor = scale.get(memory_key, _NOMINAL_FACTOR)
        controller = tier.controller_pipeline
        controller_key = f"controller:{tier.name}"
        if controller_key in clocks:
            controller = {**controller, "clock_ghz": clocks[controller_key].ghz}
        if factor == 1:
            levels.append(replace(tier, controller_pipeline=controller))
            continue
        rates = {name: getattr(tier, name) * factor for name in (
            "bandwidth_bytes_per_s", "read_ceiling_bytes_per_s", "write_ceiling_bytes_per_s",
            "shared_ceiling_bytes_per_s") if getattr(tier, name) is not None
                 and f"memory.{tier.name}.{name}" not in asserted_fields}
        write_latency = tier.write_latency_ns
        if write_latency is not None and f"memory.{tier.name}.write_latency_ns" not in asserted_fields:
            # The SRAM write timing includes one acceptance period plus
            # fixed distribution delay. The read clock-to-data remains fixed.
            write_latency += 1 / clocks[memory_key].ghz - 1 / available[memory_key][0]
        levels.append(replace(tier, **rates, write_latency_ns=write_latency, controller_pipeline=controller))
    links = {}
    for name, link in hw.links.items():
        factor = scale.get(f"link:{name}", _NOMINAL_FACTOR)
        if factor != 1 and name in hw.meta.get("floorplan_branches", {}):
            raise ValueError(f"{_FIELD}: use hardware.floorplan.bus.clock_ghz for placed link {name!r}")
        router = link.router_pipeline
        if router:
            router = {**router, "clock_ghz": clocks[f"router:{name}"].ghz}
        lane_rate = link.lane_rate_gbps
        if lane_rate is not None and f"links.{name}.lane_rate_gbps" not in asserted_fields:
            lane_rate *= factor
        links[name] = replace(link, lane_rate_gbps=lane_rate,
                              transfer_clock_ghz=(link.transfer_clock_ghz * factor if link.transfer_clock_ghz else None),
                              router_pipeline=router)
    bridges = _bridges(hw, clocks, available, explicit)
    if bridges and hw.package.static_power_w is not None:
        raise ValueError(f"{_FIELD}: handoff leakage needs component power, independent of package.static_power_w")
    if bridges:
        fabric = hw.meta.get("fabric", {})
        topology = fabric.get("memory", {})
        dies = fabric.get("dies", ())
        if dies:
            logic, = (die for die in dies if die["role"] == "logic")
            areas = defaultdict(float)
            for pair, bridge in bridges.items():
                # Register handoffs at the consumer of a cross-die route.
                # A same-host controller/device handoff belongs to that host.
                hosts = {topology[name]["host"] for endpoint in pair
                         for kind, _, name in (endpoint.partition(":"),)
                         if kind in {"memory", "device", "controller"} and name in topology}
                host = next(iter(hosts)) if len(hosts) == 1 and all(
                    endpoint.startswith(("memory:", "device:", "controller:")) for endpoint in pair
                ) else logic["name"]
                bridges[pair] = replace(bridge, host=host, on_logic_die=host == logic["name"])
                areas[host] += bridge.area_mm2
            for die in dies:
                budget = die["placement_budget"]
                used = areas[die["name"]]
                if budget["die_used_mm2"] + used > die["area_mm2"]:
                    raise ValueError(f"{_FIELD}: clock handoffs need {used:g} mm² on {die['name']}")
                budget["die_used_mm2"] += used
                if used:
                    budget["clock_handoffs_mm2"] = used
            if wafer := fabric.get("wafer_stitch"):
                from noblewoods.wafer import _neighbors

                nodes = {(row["row"], row["column"]) for row in wafer["reticles"]}
                incident = 2 * max(sum(adjacent in nodes for adjacent in _neighbors(node)) for node in nodes)
                worst = sum((bridge.area_mm2 / bridge.instances) *
                            (incident if bridge.directions_per_instance == 1 else 1)
                            for pair, bridge in bridges.items() if "router:wafer_stitch" in pair)
                region_area = wafer["max_region_used_area_mm2"] + worst
                if region_area > wafer["area_mm2_per_region"]:
                    raise ValueError(f"{_FIELD}: reticle handoffs need {worst:g} mm² in the busiest region")
                wafer["max_region_used_area_mm2"] = region_area
                wafer["max_region_clock_handoffs_mm2"] = worst
    interconnect = hw.system.interconnect
    hierarchy = hw.system.collective_hierarchy
    if interconnect.link and scale.get(f"link:{interconnect.link}", _NOMINAL_FACTOR) != 1:
        interconnect = replace(interconnect, link_bandwidth_bytes_per_s=links[interconnect.link].bandwidth_bytes_per_s)
    if within := hierarchy.get("within"):
        name = within.get("link")
        if name and scale.get(f"link:{name}", _NOMINAL_FACTOR) != 1:
            hierarchy = {**hierarchy, "within": {**within, "link_bandwidth_bytes_per_s": links[name].bandwidth_bytes_per_s}}
    system = replace(hw.system, interconnect=interconnect, collective_hierarchy=hierarchy)
    return replace(hw, compute=cores, memory=levels, links=links, system=system,
                   meta={**hw.meta, "_clock_domains": clocks, "_clock_bridges": bridges,
                         "_clock_definition": deepcopy(assertions.definition if assertions else definition),
                         "_clock_logic_domains": frozenset(clock.domain for resource, clock in clocks.items()
                                                           if resource.startswith("compute:"))}).validate()


def clock_side(hw, resource, default):
    """Select the throttle factor for an explicitly grouped resource."""
    clocks = hw.meta.get("_clock_domains")
    if not clocks or resource not in clocks:
        return default
    return "logic" if clocks[resource].domain in hw.meta["_clock_logic_domains"] else "memory"


def compute_handoff(hw, source, target, volume):
    """Count one directional, typed transfer between two installed compute ports."""
    pair = tuple(sorted((f"compute:{source}", f"compute:{target}")))
    bridge = hw.meta.get("_clock_bridges", {}).get(pair)
    return {pair: ceil(volume / bridge.word_bytes)} if bridge and volume else {}


def clocked_memory_port(hw, tier):
    clocks = hw.meta.get("_clock_domains", {})
    return any(resource in clocks for resource, _ in _stages(hw, tier))


def handoffs(hw, access, units=()):
    """Word counts from routed traffic. Every read/write shares the same bridge service."""
    bridges = hw.meta.get("_clock_bridges")
    if not bridges or not access:
        return {}
    clocks = hw.meta["_clock_domains"]
    core = next((f"compute:{name}" for name in units if f"compute:{name}" in clocks), None)
    if core is None:
        core = _transport_endpoint(hw)
    work = defaultdict(int)
    levels = {tier.name: tier for tier in hw.memory}
    staged_from = {}
    staged_to = defaultdict(set)
    for tier, tensors in access.items():
        for key, item in tensors.items():
            if not item.staged or not item.bytes:
                continue
            candidates = (item.staging_source[1],) if item.staging_source else access.keys()
            for home in candidates:
                if tier not in (levels[home].staged_through or ()):
                    continue
                tensor = item.staging_source[0] if item.staging_source else key.removesuffix(f"@{home}")
                original = access.get(home, {}).get(tensor)
                if original and not original.staged and stages_tensor(key, item, tensor, home):
                    staged_from[tier, key] = (tensor, home)
                    staged_to[tensor, home].add(tier)
                    break

    def data_words(tier, stages, traffic):
        for pair, index in _memory_crossings(hw, tier, stages, clocks):
            if pair not in bridges:
                continue
            width = bridges[pair].word_bytes
            for useful, device in traffic:
                carried = device if index is not None and is_dram_attachment(tier, index) else useful
                work[pair] += ceil(carried.read_bytes / width) + ceil(carried.write_bytes / width)

    for tier in hw.memory:
        tensors = access.get(tier.name)
        if not tensors:
            continue
        tier_owner = f"compute:{tier.owner}"
        endpoint = (tier_owner if tier_owner in clocks else core, None)
        granule = _access_granule(tier)
        traffic = memory_access_directions(tier, tensors.values())
        for key, item in tensors.items():
            tensor, home = staged_from.get((tier.name, key), (key, tier.name))
            chain = (home, *(levels[home].staged_through or ()))
            following = chain[chain.index(tier.name) + 1:] if tier.name in chain else ()
            stage = next((levels[name] for name in following if name in staged_to[tensor, home]), None)
            route = _staging_route(hw, tier, stage) if stage else (*_stages(hw, tier), endpoint)
            visits = memory_access_directions(tier, (item,))
            if (tier.name, key) in staged_from:
                # The backing leg transfers one side of the buffer visit.
                # The compute route carries only the complementary side.
                traffic_home = memory_access_directions(levels[home], (access[home][tensor],))
                visits = [(useful, useful) for useful, _ in traffic_home]
            data_words(tier, route, visits)
        for pair, _ in _memory_crossings(hw, tier, (*_stages(hw, tier, command=True), endpoint), clocks):
            if pair not in bridges:
                continue
            command_bytes = (tier.controller_pipeline or {}).get("request_bytes")
            words_per_command = ceil(command_bytes / bridges[pair].word_bytes) if command_bytes else 1
            for _, wire in traffic:
                requests = ceil(wire.read_bytes / granule)
                if tier.dram_timing:
                    requests += ceil(wire.write_bytes / granule)
                work[pair] += requests * words_per_command
    return dict(work)


def link_handoffs(hw, name, outgoing=float(), incoming=float(), *, include_bank=True):
    """Price launch and capture once at the local endpoint of a routed link."""
    bridges = hw.meta.get("_clock_bridges")
    if not bridges or not outgoing and not incoming:
        return {}
    stages = _network_stages(hw, name)
    if not include_bank:
        stages = stages[:-1]
    return {pair: ceil(outgoing / bridge.word_bytes) + ceil(incoming / bridge.word_bytes)
            for pair, _ in _pairs(stages, hw.meta["_clock_domains"])
            if (bridge := bridges.get(pair)) is not None}


def stitch_handoffs(hw, name, transfer):
    """Count words and schedule rounds on physical ports and tree edges."""
    if not transfer.recipe or not hw.meta.get("_clock_bridges"):
        return {}
    from noblewoods.wafer import _tree_depths

    bridges = hw.meta["_clock_bridges"]
    clocks = hw.meta["_clock_domains"]
    reticles = tuple((row["row"], row["column"]) for row in hw.meta["fabric"]["wafer_stitch"]["reticles"])
    paths = tuple(pair for pair, _ in _pairs(_network_stages(hw, name), clocks) if pair in bridges)
    kind, first, second = transfer.recipe
    work = {}
    if kind == "packets":
        for pair in paths:
            bridge = bridges[pair]
            wire = f"link:{name}" in pair
            available = defaultdict(int)
            received = words = span = 0
            for source, destinations, size in first:
                consumers = tuple(dict.fromkeys(target for target in destinations if target != source))
                if not consumers or not size:
                    continue
                count = ceil(size / bridge.word_bytes)
                groups = ceil(count / bridge.parallel_words)
                tree, _ = _tree_depths(source, consumers, reticles)
                ready = {source: int()}
                if wire:
                    # Distinct directed edges can advance concurrently. Every
                    # traversal reserves a converter at both physical ends.
                    for edge, _ in sorted(tree, key=lambda row: row[1]):
                        start = max(ready[edge[0]], available[edge])
                        ready[edge[1]] = available[edge] = start + 2 * groups
                    words += 2 * len(tree) * count
                    finish = max(ready[target] for target in consumers)
                else:
                    ready[source] = available[source] = available[source] + groups
                    for target in consumers:
                        available[target] = max(available[target], ready[source], received if second else 0) + groups
                    words += (1 + len(consumers)) * count
                    finish = max(available[target] for target in consumers)
                span = max(span, finish)
                if second:
                    received = finish
            if words:
                work[pair] = words, span
    else:
        for pair, (words, groups) in stitch_handoffs(hw, name, first).items():
            count = second if kind == "repeat" else 1
            work[pair] = words * count, groups * count
        if kind == "sequence":
            for pair, (words, groups) in stitch_handoffs(hw, name, second).items():
                prior_words, prior_groups = work.get(pair, (0, 0))
                work[pair] = prior_words + words, prior_groups + groups
    return work


# These are operation operands, before the one returned result. An
# out-of-domain issue sends its complete operand tuple to the remote unit.
_OPERANDS = {
    **dict.fromkeys(("exp", "exp2", "sqrt", "rsqrt", "recip", "convert", "abs", "neg", "log",
                     "log2", "tanh", "sigmoid"), len(("value",))),
    **dict.fromkeys(("add", "sub", "mul", "div", "max", "min", "compare", "reduce"), len(("left", "right"))),
    **dict.fromkeys(("fma", "select"), len(("first", "second", "addend"))),
}


def vector_handoffs(hw, owner, target, op):
    pair = tuple(sorted((f"compute:{owner}", f"compute:{target}")))
    bridge = hw.meta.get("_clock_bridges", {}).get(pair)
    if bridge is None:
        return {}
    word = bridge.word_bytes * _BITS
    bits = FORMAT_BITS[op.compute_fmt]
    words = 0
    for operation, count in op.vector_ops.items():
        if operation not in _OPERANDS:
            raise ValueError(f"{_FIELD}: vector operation {operation!r} needs a typed crossing operand count")
        words += ceil(count * _OPERANDS[operation] * bits / word) + ceil(count * bits / word)
    return {pair: words}


def kernel_handoffs(hw, kernel):
    # Ordered memory phases own their visits. The parent owns network traffic.
    work = defaultdict(int, kernel.compute_handoffs)
    if not kernel.ordered_memory and not kernel.clock_memory_routed:
        owners = (kernel.clock_owner,) if kernel.clock_owner else kernel.units
        for pair, words in handoffs(hw, kernel.access, owners).items():
            work[pair] += words
    bridges = hw.meta["_clock_bridges"]
    rounds = {pair: ceil(words / bridges[pair].parallel_words) for pair, words in work.items()}
    for physical, payload, repeats, stripes in kernel.clock_collectives:
        for pair, words in link_handoffs(hw, physical, payload, payload).items():
            work[pair] += words * repeats
            # Each stripe shares the port service. Switching is billed per rank.
            rounds[pair] = rounds.get(pair, 0) + ceil(words / bridges[pair].parallel_words) * repeats * stripes
    if kernel.wafer_transfers:
        for transfer in kernel.wafer_transfers:
            for pair, (words, groups) in stitch_handoffs(hw, "wafer_stitch", transfer).items():
                work[pair] += words
                rounds[pair] = rounds.get(pair, 0) + groups
    return {pair: (words, rounds[pair]) for pair, words in work.items()}


def charges(hw, work, logic=_NOMINAL_FACTOR, memory=_NOMINAL_FACTOR):
    bridges = hw.meta.get("_clock_bridges", {})
    counts = {pair: demand if isinstance(demand, tuple) else (demand, ceil(demand / bridges[pair].parallel_words))
              for pair, demand in work.items()}
    return {bridge_component(pair): (groups * bridge.seconds(
                *(logic if clock_side(hw, endpoint, "memory") == "logic" else memory for endpoint in pair)),
                words * bridge.send_pj * 1e-12)
            for pair, (words, groups) in counts.items() if words for bridge in (bridges[pair],)}


def bridge_component(pair):
    return COMPONENT_PREFIX + " ↔ ".join(pair)


def handoff_evidence(bridge):
    ceiling = cell_clock_limit_ghz()
    return {
        "kind": "default_assumption",
        "source_class": "local_characterization",
        "source": _SOURCE,
        "scope": ESTIMATE_SCOPE,
        "cell_clock_limit_ghz": ceiling,
        "service_cycles_each_side": _HANDOFF_CYCLES,
        "width_extrapolated": bridge.width_extrapolated,
        "unqualified_endpoint_clocks": {
            endpoint: ghz for endpoint, ghz in zip(bridge.endpoints, (bridge.source_ghz, bridge.destination_ghz))
            if ghz > ceiling
        },
    }


def report_domains(hw, effective=None, minimum=None, binding=(), *, logic=(_NOMINAL_FACTOR, _NOMINAL_FACTOR),
                   memory=_NOMINAL_FACTOR, energy=None, step_s=None, tree_charge=None):
    clocks = hw.meta.get("_clock_domains")
    if not clocks:
        return {}
    domains = {}
    for resource, clock in clocks.items():
        row = domains.setdefault(clock.domain, {"clock_ghz": clock.ghz, "members": {},
                                                "binding_resources": []})
        kind, _, name = resource.partition(":")
        factors = logic if clock_side(hw, resource, "memory") == "logic" else (memory, memory)
        average, lowest = (factor * clock.ghz for factor in factors)
        if kind == "compute":
            average = (effective or {}).get(name, average)
            lowest = (minimum or {}).get(name, lowest)
        row["members"][resource] = {"ceiling_ghz": clock.ceiling, "source": clock.source,
                                    "effective_ghz": average, "minimum_ghz": lowest}
        prefix = resource + ":"
        if any(term == resource or term.startswith(prefix) for term in binding) or any(
                bridge_component(pair) in binding and resource in pair
                                      for pair in hw.meta["_clock_bridges"]):
            row["binding_resources"].append(resource)
    buses = {name: {"core_clock_ghz": handoff["core_clock_ghz"],
                    "bus_clock_ghz": handoff["bus_clock_ghz"],
                    "latency_ns": handoff["latency_ns"], "source": handoff["source"],
                    "service_status": "unknown", "service_scope": BUS_SERVICE_SCOPE}
             for name, handoff in hw.meta.get("_clock_bus_handoffs", {}).items()}
    handoffs = hw.meta["_clock_bridges"]
    scope = {"estimate_scope": ESTIMATE_SCOPE, "cell_clock_limit_ghz": cell_clock_limit_ghz()} if handoffs else {}
    summary = {"domains": domains, **scope, **({"placed_bus_handoffs": buses} if buses else {}), "crossings": [
        {"endpoints": pair, "word_bytes": bridge.word_bytes, "area_mm2": bridge.area_mm2,
         "leakage_w": bridge.leakage_w, "idle_clock_w": bridge.idle_clock_w,
         "energy_pj_per_word": bridge.send_pj,
         "host": bridge.host, "on_logic_die": bridge.on_logic_die, "instances": bridge.instances,
         "directions_per_instance": bridge.directions_per_instance,
         "parallel_words": bridge.parallel_words,
         "bytes_per_s": bridge.parallel_words * bridge.word_bytes / bridge.seconds(),
         "service_cycles_each_side": _HANDOFF_CYCLES, "service_s_per_word": bridge.seconds(),
         "scope": ESTIMATE_SCOPE, "unqualified_endpoint_clocks": {
             endpoint: clocks[endpoint].ghz for endpoint in pair if clocks[endpoint].ghz > scope["cell_clock_limit_ghz"]},
         "width_extrapolated": bridge.width_extrapolated, "source": _SOURCE}
        for pair, bridge in hw.meta["_clock_bridges"].items()]}
    from noblewoods.derivations.clock_tree import crossing_energy_by_domain, domain_distribution

    # Labelled additions: the in-domain clock tree (reported, or charged when the evaluation charged it)
    # and the charged crossing energy split by domain when an evaluation supplies its energy ledger.
    summary["distribution"] = domain_distribution(hw)
    if tree_charge and summary["distribution"]:
        summary["distribution"]["charged"] = True
        summary["distribution"]["charged_energy"] = tree_charge
    if energy is not None:
        summary["crossing_energy_by_domain"] = crossing_energy_by_domain(summary, energy, step_s)
    return summary


def format_domains(summary):
    if scope := summary.get("estimate_scope"):
        yield f"  {scope} Mapped cell-clock limit {summary['cell_clock_limit_ghz']:g} GHz."
    for name, row in summary["domains"].items():
        binding = ", ".join(row["binding_resources"])
        yield f"  Clock domain {name} at {row['clock_ghz']:g} GHz" + (f" · binds {binding}" if binding else "")
        for resource, member in row["members"].items():
            yield (f"    {resource} · ceiling {member['ceiling_ghz']:g} GHz · "
                   f"effective {member['effective_ghz']:g} GHz · minimum {member['minimum_ghz']:g} GHz")
    for name, handoff in summary.get("placed_bus_handoffs", {}).items():
        yield (f"  Placed bus handoff {name} · {handoff['core_clock_ghz']:g} ↔ "
               f"{handoff['bus_clock_ghz']:g} GHz · {handoff['latency_ns']:g} ns in the wire model · "
               f"{handoff['service_scope']}")
    for bridge in summary["crossings"]:
        endpoints = " ↔ ".join(bridge["endpoints"])
        yield (f"  Clock crossing {endpoints} · {bridge['word_bytes']} B per word × {bridge['parallel_words']} · "
               f"{bridge['bytes_per_s']:g} B/s · {bridge['service_s_per_word'] * _HZ:g} ns word service · "
               f"{bridge['energy_pj_per_word']:g} pJ/word · {bridge['area_mm2']:g} mm² · "
               f"{bridge['leakage_w']:g} W leakage · {bridge['idle_clock_w']:g} W idle clock"
               f" · {bridge['instances']} installed × {bridge['directions_per_instance']} directions"
               + (f" on {bridge['host']}" if bridge["host"] else "")
               + (" · extrapolated width" if bridge["width_extrapolated"] else ""))
        for endpoint, frequency in bridge["unqualified_endpoint_clocks"].items():
            yield f"    {endpoint} at {frequency:g} GHz is an unqualified protocol cadence."
    from noblewoods.derivations.clock_tree import format_distribution

    yield from format_distribution(summary)
