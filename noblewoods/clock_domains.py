"""Physical clock groups and serialized, flow-controlled word handoffs."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from math import ceil, isclose, isfinite
from sys import float_info

from noblewoods._resources import resource_path
from noblewoods.derivations import pulp_fifo
from noblewoods.dram_timing import (
    controller_burst_bytes, dram_bandwidth, host_request_links, is_dram_attachment, memory_access_directions,
)
from noblewoods.ir import FORMAT_BITS
from noblewoods.mappers.base import MATRIX_KINDS, VECTOR_KINDS, link_path, serial_sector_bytes, stages_tensor

_FIELD = "hardware.clock_domains"
_HZ = 1e9
_PS = 1e-12
_BITS = 8
_NOMINAL_FACTOR = 1.0
_SYNCHRONIZER_STAGES = 2
_HANDOFF_CYCLES = len(("assert", "release")) * (_SYNCHRONIZER_STAGES + 1)
_HANDOFF_DIRECTIONS = ("send", "receive")
COMPONENT_PREFIX = "clock crossing "
_HANDOFF_RECORD = "nangate45_four_phase_handoff.json"
_HANDOFF_PROXY = "nangate45_clock_handoff.json"
_SOURCE = ("Nangate45 mapped toggle handoff as a proxy for four-phase area, power and cell timing. "
           f"data/openroad/{_HANDOFF_PROXY}")
_FIFO_SOURCE = ("PULP common_cells cdc_fifo_gray with destination spill register, routed Nangate45. "
                f"data/openroad/{pulp_fifo.FILE}")
ESTIMATE_SCOPE = ("Pre-layout Nangate45 clock handoff estimate. Routed skew, clock distribution and "
                  "metastability reliability are unqualified.")
BUS_SERVICE_SCOPE = ("Register latency and wire capacity are priced. Sustained unequal-clock control "
                     "service is unknown.")


@lru_cache
def _characterization():
    measured = resource_path("data", "openroad", _HANDOFF_RECORD)
    if measured.is_file():
        data = json.loads(measured.read_text())
        if (data.get("protocol") != "four_phase" or not data.get("provenance", {}).get("tools_sha256")
                or not all(point.get("mapped_netlist_sha256") for point in data.get("points", ()))):
            raise ValueError(f"{_FIELD}.crossing: four-phase characterization identity mismatch")
        return data
    return json.loads(resource_path("data", "openroad", _HANDOFF_PROXY).read_text())


def _handshake_source():
    if _characterization().get("protocol") == "four_phase":
        return f"Nangate45 mapped and simulated four-phase handoff. data/openroad/{_HANDOFF_RECORD}"
    return _SOURCE


# The handshake returns its request and acknowledgement low between word groups.
# The FIFO uses independently clocked Gray pointers and the destination spill register.
HANDSHAKE = "four_phase_handshake"
ASYNC_FIFO = "pipelined_async_fifo"
CONTROL = "control"
DESCRIPTOR = "descriptor"
CROSSING_STYLES = (HANDSHAKE, ASYNC_FIFO)
# The word is available to the spill register after two destination synchronizer edges.
# The next edge loads the spill register and the following edge consumes the word.
_FIFO_LATENCY_PERIODS = 0.5 + _SYNCHRONIZER_STAGES + 1
# Bound pointer propagation, capture and phase at each end with whole periods.
_FIFO_ROUND_TRIP_PERIODS = 1 + _SYNCHRONIZER_STAGES + 1
_MIN_FIFO_DEPTH = 4


def crossing_style(definition):
    """The pipelined FIFO unless the design declares ``clock_domains.crossing: four_phase_handshake``."""
    raw = (definition.get("clock_domains") or {}).get("crossing", ASYNC_FIFO)
    if raw not in CROSSING_STYLES:
        raise ValueError(f"{_FIELD}.crossing: choose {' or '.join(CROSSING_STYLES)}")
    return raw


def installed_crossing(hw):
    """The crossing style the hardware's clock declaration chose (the pipelined FIFO when it chose none)."""
    return crossing_style(hw.meta.get("_clock_definition") or {})


def synchronizer_stages(*ghz):
    """Flops per pointer synchronizer that meet the MTBF target, from the ngspice DFF_X1 metastability record.

    Nominal per-bit estimate with the faster clock and a pointer transition every cycle."""
    from noblewoods.derivations.synchronizer import stages_for

    fast = max(ghz) * _HZ
    return stages_for(fast, fast)


def fifo_depth(*ghz, stages=_SYNCHRONIZER_STAGES):
    """Smallest power-of-two depth that sustains one word per slower cycle over the worst-case pointer round trip.

    In flight: f_slow x (N + 2) (T_a + T_b) words (N synchronizer edges, one registered flag and one phase period
    on each side). The Gray-pointer storage is a power of two."""
    slow = min(ghz)
    words = slow * (_FIFO_ROUND_TRIP_PERIODS + stages - _SYNCHRONIZER_STAGES) * sum(1 / g for g in ghz)
    # Never shallower than the smallest mapped depth, so every installed FIFO is a characterized one or larger.
    depth = _MIN_FIFO_DEPTH
    while depth < words and not isclose(depth, words):
        depth *= 2
    return depth


def _fifo_group_seconds(clock, saturation):
    return 1 / (saturation * clock) / _HZ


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
    send_pj: float | None
    source_ghz: float
    destination_ghz: float
    host: str | None = None
    on_logic_die: bool = True
    instances: int = 1
    directions_per_instance: int = len(_HANDOFF_DIRECTIONS)
    style: str = HANDSHAKE
    depth: int | None = None
    sync_stages: int = _SYNCHRONIZER_STAGES
    mapped_fifo_bits: int | None = None
    mapped_fifo_clock_limits: tuple[float, float] | None = None
    saturation_fraction: float = 1.0
    reverse: bool | None = None
    routed_fifo: tuple[pulp_fifo.RoutedEvidence | None, ...] = ()
    fifo_power: tuple[pulp_fifo.LaneEstimate, ...] = ()
    # Lanes per direction (forward, reverse) when the two directions carry different streams.
    lanes: tuple[int, int] | None = None

    def lane_count(self, reverse=None):
        """Lanes that carry one direction's words; the wider direction when the direction is unknown."""
        return self.lanes[int(reverse)] if self.lanes and reverse is not None else self.parallel_words

    def word_energy_j(self, words):
        return words * self.send_pj * 1e-12

    def interval_energy_j(self, leg, timelines, *, start_ps, end_ps):
        """Price one installed direction with concrete per-lane window evidence."""
        if (not self.routed_fifo or leg.pair[:2] != self.endpoints
                or self.reverse is not None and self.reverse != leg.reverse):
            raise ValueError(f"{pulp_fifo.FIELD}: FIFO visit does not match the installed direction")
        evidence = self.routed_fifo[int(leg.reverse)] if self.reverse is None else self.routed_fifo[0]
        if evidence is None:
            raise ValueError(f"{pulp_fifo.FIELD}: no routed capture matches the FIFO geometry and clock pair")
        ghz = (self.destination_ghz, self.source_ghz) if leg.reverse else (self.source_ghz, self.destination_ghz)
        point = evidence.point
        if ghz != (1000 / point.write_period_ps, 1000 / point.read_period_ps):
            raise ValueError(f"{pulp_fifo.FIELD}: clock periods were checked for timing only")
        return evidence.estimate_lane_bank_energy_j(point, timelines,
                                                    lane_demands=leg.lane_demands(self.lane_count(leg.reverse)),
                                                    start_ps=start_ps, end_ps=end_ps)

    @property
    def width_extrapolated(self):
        return self.style == HANDSHAKE and self.word_bytes * _BITS > _characterization()["points"][-1]["bits"]

    def seconds(self, source_factor=_NOMINAL_FACTOR, destination_factor=_NOMINAL_FACTOR):
        """Service interval of one word group."""
        if self.style == ASYNC_FIFO:
            # Once filled, one group per cycle of the slower clock (the depth covers the pointer round trip).
            slow = min(self.source_ghz * source_factor, self.destination_ghz * destination_factor)
            return _fifo_group_seconds(slow, self.saturation_fraction)
        # Both assertion and release cross two synchronizer stages and a receiving decision edge
        # on each side. The source can launch after the synchronized acknowledgement is low.
        return _HANDOFF_CYCLES * (1 / (self.source_ghz * source_factor)
                                  + 1 / (self.destination_ghz * destination_factor)) / _HZ

    def latency(self, source_factor=_NOMINAL_FACTOR, destination_factor=_NOMINAL_FACTOR, *, reverse=None):
        """Fill latency before the first group arrives; zero for the handshake, whose interval already holds it."""
        if self.style != ASYNC_FIFO:
            return float()
        source = self.source_ghz * source_factor
        destination = self.destination_ghz * destination_factor
        # Aggregate callers use the conservative direction until a direction is known.
        receiver = min(source, destination) if reverse is None else source if reverse else destination
        return (_FIFO_LATENCY_PERIODS + self.sync_stages - _SYNCHRONIZER_STAGES) / receiver / _HZ


def clock_mode(definition):
    if "clock_domains" not in definition:
        return "independent"
    raw = definition["clock_domains"]
    _mapping(raw, _FIELD, {"mode", "domains", "crossing"})
    mode = raw.get("mode", "independent")
    crossing_style(definition)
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
    _mapping(raw, _FIELD, {"mode", "domains", "crossing"})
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


@lru_cache
def cell_clock_limit_ghz(style=HANDSHAKE):
    if style != HANDSHAKE:
        raise ValueError("FIFO clock limits require the selected geometry")
    record = _characterization()
    slack_ns = min(point["busy"]["setup_slack_ns"] for point in record["points"])
    return 1 / (max(record["setup_constraints_ns"]) - slack_ns)


def validate_handoff_clock(ghz, field, *, protocol=False, style=HANDSHAKE):
    if not representable_clock(ghz):
        raise ValueError(f"{field}: give a positive GHz clock with a finite, representable period")
    if style == HANDSHAKE and not protocol:
        ceiling = cell_clock_limit_ghz(style)
        if ghz > ceiling:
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


def _stages(hw, tier):
    """Device to consumer. A controller splits the device-side and host-side links."""
    links = link_path(tier)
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


def _host_request_stages(hw, tier):
    """Controller to host. The device CA port already has protocol timing."""
    if not tier.controller_pipeline:
        return ()
    if tier.request_path is None:
        links = link_path(tier)
        if links and _descriptor_granule(tier):
            raise ValueError(f"hardware.memory.{tier.name}.request_path: declare the host descriptor route")
        links = links[tier.controller_pipeline.get("memory_side_links", len(links)):]
    else:
        links = tuple(reversed(host_request_links(tier)))
    stages = [(f"controller:{tier.name}", None)]
    for index, name in enumerate(links):
        if _placed_handoff(hw, name):
            device, bank = _bus_ports(name)
            stages.extend(((device, index), (f"link:{name}", index), (bank, index)))
        else:
            stages.append((f"link:{name}", index))
        stages.append((f"router:{name}", index))
    return tuple(stages)


def _pairs(stages, clocks, *, directed=False):
    previous = None
    for resource, index in stages:
        if resource not in clocks:
            continue
        if previous is not None and clocks[previous].domain != clocks[resource].domain:
            yield (previous, resource) if directed else tuple(sorted((previous, resource))), index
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


def _tier_payload_rate(hw, tier):
    from noblewoods.mappers.base import level_bandwidth
    from noblewoods.physical_floor import _memory_port

    port = _memory_port(hw, tier)
    directions = (port.read_bytes_per_s, port.write_bytes_per_s)
    detail = hw.meta.get("fabric", {}).get("memory", {}).get(tier.name, {})
    device = (max(dram_bandwidth(tier, read_fraction=fraction)["effective_bytes_per_s"]
                  for fraction in (0.0, 1.0)) if tier.dram_timing else
              level_bandwidth(hw, tier) * tier.stream_efficiency if tier.stream_efficiency is not None else None)
    rates = [level_bandwidth(hw, tier), device, port.shared_bytes_per_s,
             max(directions) if all(directions) else None, detail.get("controller_path_bytes_per_s")]
    rates.extend(hw.link(name).bandwidth_bytes_per_s for name in link_path(tier))
    return min((rate for rate in rates if rate), default=None)


def _endpoint_bandwidth(hw, endpoint):
    """Installed payload rate after clock and sourced bandwidth assertions."""
    from noblewoods.mappers.base import level_by_name

    kind, _, name = endpoint.partition(":")
    if kind == "compute":
        unit = hw.unit(name)
        intake = unit.operand_ingress_bytes_per_s
        if intake is None and unit.kind in MATRIX_KINDS and endpoint == _transport_endpoint(hw):
            peak = hw.meta.get("fabric", {}).get("logic", {}).get("ingress", {}).get("peak_bytes_per_s", {})
            intake = max(peak.values(), default=float())
        return intake or None
    if kind in {"memory", "controller", "device"}:
        return _tier_payload_rate(hw, level_by_name(hw, name))
    if kind == "link":
        link = hw.link(name)
        rate = link.bandwidth_bytes_per_s
        clock = link.transfer_clock_ghz or (link.derived_from or {}).get("clock_ghz")
        if rate and clock and link.lanes and link.wires_per_bit:
            # The endpoint registers one installed payload word per transfer
            # clock, so it streams no faster than that word rate.
            rate = min(rate, ceil(link.lanes / link.wires_per_bit / _BITS) * clock * _HZ)
        return rate or None
    if kind in {"router", "port"}:
        return hw.link(name.rsplit(":", 1)[0] if kind == "port" else name).bandwidth_bytes_per_s or None
    return None


def _vector_bound(unit, per_op, stream):
    """Largest rate over the unit's stated vector_rates of rate × per-op elements × element
    width × clock, with the op that sets it named in the basis."""
    candidates = []
    for key, rate in unit.vector_rates.items():
        op, _, fmt = key.partition(":")
        if op not in _OPERANDS:
            raise ValueError(f"compute.{unit.name}.vector_rates.{key}: vector operation {op!r} needs a typed "
                             "crossing operand count")
        if fmt and fmt not in FORMAT_BITS:
            raise ValueError(f"compute.{unit.name}.vector_rates.{key}: unknown element format {fmt!r}")
        elements = per_op(op)
        width = fmt.upper() or "FP32"
        candidates.append((unit.count * rate * elements * FORMAT_BITS[fmt or "fp32"] / _BITS * unit.freq_ghz * _HZ,
                           f"upper bound: datapath {stream} rate; mapped traffic not used "
                           f"({key} rate x {elements} {stream}s per op x {width} x clock"
                           f"{'' if fmt else '; element width FP32, the unit states none'})"))
    # The first stated op among equal rates names the basis.
    return max(candidates, key=lambda candidate: candidate[0])


def _consumer_intake(hw, endpoint, tier):
    """Operand rate a consumer can take from a memory it shares: a matrix unit's
    declared operand ingress, or the largest over a vector unit's stated vector_rates of
    rate × that op's operands × element width × clock, the datapath upper bound."""
    unit = hw.unit(endpoint.partition(":")[2])
    if unit.operand_ingress_bytes_per_s:
        return unit.operand_ingress_bytes_per_s, "declared operand ingress (hardware ceiling)"
    logic = hw.meta.get("fabric", {}).get("logic", {})
    if unit.kind in MATRIX_KINDS and (peak := logic.get("ingress", {}).get("peak_bytes_per_s")):
        return max(peak.values()), "logic operand ingress peak (hardware ceiling)"
    if unit.kind in MATRIX_KINDS:
        raise ValueError(f"compute.{unit.name}.operand_ingress_bytes_per_s: {unit.name} shares memory {tier.name} "
                         "with other consumers; declare its operand intake so its crossing can be sized to the "
                         "smaller of its intake and the memory rate")
    if not unit.vector_rates:
        raise ValueError(f"compute.{unit.name}.vector_rates: {unit.name} shares memory {tier.name} with other "
                         "consumers; state its vector issue rates (element-ops per cycle by operation) so its "
                         "crossing can be sized to the smaller of its datapath operand rate and the memory rate")
    # The crossing is installed before any workload is mapped, so the per-op memory operand
    # traffic of the mapped kernels is not known here; the datapath bounds it from above.
    return _vector_bound(unit, _OPERANDS.__getitem__, "operand")


def _consumer_results(hw, endpoint):
    """Result rate a consumer writes back, or None when the unit states nothing that bounds
    it: a vector unit's largest stated vector rate × one result per op × element width ×
    clock; a matrix array's output egress, one accumulated result per column per cycle
    (and drain rows × columns for output-stationary service) × accumulator width × clock."""
    kind, _, name = endpoint.partition(":")
    if kind != "compute":
        return None, None
    unit = hw.unit(name)
    if unit.kind in VECTOR_KINDS and unit.vector_rates:
        return _vector_bound(unit, lambda op: 1, "result")
    if unit.kind in MATRIX_KINDS and len(unit.shape) == 2 and unit.macs_per_pe_per_cycle:
        _, cols = unit.shape
        drain = unit.output_drain_rows_per_cycle or 1
        fmt, macs = max(unit.macs_per_pe_per_cycle.items(),
                        key=lambda item: item[1] * FORMAT_BITS[unit.accumulator_fmt.get(item[0], item[0])])
        out = unit.accumulator_fmt.get(fmt, fmt)
        return (unit.count * drain * cols * macs * FORMAT_BITS[out] / _BITS * unit.freq_ghz * _HZ,
                f"upper bound: array output egress; mapped traffic not used ({cols} columns x {drain} drain rows x "
                f"{macs:g} {fmt.upper()} results per column per cycle x {out.upper()} x clock x {unit.count} arrays)")
    return None, None


def _stream_lanes(rate, width, clock, saturation=1.0):
    if saturation == 1.0:
        # Ideal issue width is one word per clock, including for handshake descriptors.
        lane_rate = width * clock * _HZ
        lanes = int(rate / lane_rate)
        return lanes + 1 if lanes * lane_rate < rate else max(1, lanes)

    interval = _fifo_group_seconds(clock, saturation)
    lane_rate = width / interval
    lanes = int(rate / lane_rate)
    # Use the same whole-bank capacity as the bridge report.
    if lanes * width / interval < rate:
        lanes += 1
    return max(1, lanes)


def _parallelism(hw, pair, width, available, clocks=None, style=HANDSHAKE, route_limit=None, saturation=1.0):
    if style == ASYNC_FIFO and clocks is not None:
        # Rate matching: the crossing datapath (parallel FIFOs of one access word each) moves at least the stream
        # bandwidth of the path it sits on, one word group per cycle of the slower clock. The narrower endpoint
        # sets the stream; without a declared rate on either side, one FIFO per installed unit as before.
        rates = [rate for endpoint in pair if (rate := _endpoint_bandwidth(hw, endpoint))]
        if route_limit:
            rates.append(route_limit)
        if rates:
            slow = min(clocks[endpoint].ghz for endpoint in pair)
            return _stream_lanes(min(rates), width, slow, saturation)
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


def _sampled_fifo_word_bytes():
    return pulp_fifo.max_word_bits() // _BITS


def _descriptor_granule(tier):
    """Use the host transaction already priced by the controller and request wires."""
    return controller_burst_bytes(tier) if "request_bytes" in (tier.controller_pipeline or {}) else None


def _command_bridge_key(pair, tier):
    return (*pair, DESCRIPTOR if _descriptor_granule(tier) else CONTROL)


def _command_word_bytes(tier):
    # A controller with unknown packet width reserves one access-granule word.
    width = (tier.controller_pipeline or {}).get("request_bytes", _access_granule(tier))
    if type(width) not in (int, float) or not 0 < width < float("inf") or int(width) != width:
        raise ValueError(f"hardware.memory.{tier.name}.controller_pipeline.request_bytes: "
                         "give a positive whole command word width")
    return int(width)


def _command_crossings(hw, tier, endpoint, clocks):
    route = (*_host_request_stages(hw, tier), endpoint)
    declared = _declared_controller_handoff(tier, route, clocks)
    for endpoints, _ in _pairs(route, clocks, directed=True):
        pair = tuple(sorted(endpoints))
        if pair != declared and not _paid_bus(hw, pair, clocks):
            yield _command_bridge_key(pair, tier), endpoints == pair


SHARE_BASIS = ("FIFO lanes serve one crossing, and each crossing carries only its own consumer's stream in each "
               "direction. Read lanes carry the smaller of the consumer's operand intake (matrix: declared operand "
               "ingress; vector: the largest stated vector rate × that op's source operands × element width × clock, "
               "the datapath upper bound on its memory operand traffic) and the memory read rate. Write lanes carry "
               "the smaller of its result stream (vector: the same bound with one result per op; matrix: array output "
               "egress) and the memory write rate. The memory port limits concurrent streams: "
               "the schedule charges every kernel's traffic on the memory at the memory's own rate and holds a "
               "shared memory port while a kernel uses it.")


def _bridges(hw, clocks, available, explicit, style=ASYNC_FIFO, *, effective, shares=None):
    shares = {} if shares is None else shares
    widths = {}
    limits = defaultdict(float)
    request_rates = defaultdict(float)
    request_directions = defaultdict(set)
    levels = {tier.name: tier for tier in hw.memory}
    levels_effective = {tier.name: tier for tier in effective.memory}
    rates = {tier.name: _tier_payload_rate(effective, tier) or 0.0 for tier in effective.memory}

    def payload(source, route, rate, carried=None, combine=float.__add__):
        # Each direction is sized to its own stream: reads leave the memory at
        # its read rate and writes return at its write rate.
        from noblewoods.physical_floor import _memory_port

        port = _memory_port(effective, levels_effective[source.name])
        rates = rate if isinstance(rate, tuple) else (rate, rate)
        streams = tuple(min(filter(None, (stream, ceiling)), default=0.0)
                        for stream, ceiling in zip(rates, (port.read_bytes_per_s, port.write_bytes_per_s)))
        fifo = _declared_controller_handoff(source, route, clocks)
        for endpoints, _ in _pairs(route, clocks, directed=True):
            pair = tuple(sorted(endpoints))
            if pair == fifo or _paid_bus(hw, pair, clocks):
                continue
            _reserve_word(widths, source, pair)
            reverse = endpoints != pair
            for backwards, stream in ((reverse, streams[0]), (not reverse, streams[1])):
                if carried is None:
                    limits[pair, backwards] = max(limits[pair, backwards], stream)
                else:
                    carried[pair, backwards] = combine(carried[pair, backwards], stream)

    def commands(tier, endpoint, rate, requested, combine=float.__add__):
        granule = _descriptor_granule(tier)
        for key, reverse in _command_crossings(hw, tier, endpoint, clocks):
            width = _command_word_bytes(tier)
            widths[key] = max(width, widths.get(key, 0))
            request_directions[key].add(reverse)
            # A control handshake serves one access granule per lane, so it gets
            # lanes for the request rate, as a descriptor lane does.
            step = granule or _access_granule(tier)
            if step:
                requested[key] = combine(requested[key], rate / step)

    cores = [(f"compute:{unit.name}", None) for unit in hw.compute]
    for tier in hw.memory:
        ports = [core for core in cores if tier.owner is None or core[0] == f"compute:{tier.owner}"]
        chain = (tier, *(levels[name] for name in tier.staged_through or ()))
        for source, target in zip(chain, chain[1:]):
            route = _staging_route(hw, source, target)
            rate = min(rates.get(source.name, 0.0), rates.get(target.name, 0.0))
            payload(source, route, rate)
        # Each consumer's crossing carries only its own stream in each direction: reads
        # the smaller of its operand intake and the memory rate, writes the smaller of its
        # result stream and the memory rate. The memory's rate is not divided in lane
        # counts; the schedule bounds concurrent streams by the memory rate.
        rate = rates.get(tier.name, 0.0)
        results = [_consumer_results(effective, core[0]) if core[0] else (None, None) for core in ports or [(None, None)]]
        if len(ports) > 1:
            intakes, bases = zip(*(_consumer_intake(effective, core[0], tier) for core in ports))
            demands = [(min(rate, intake), min(rate, result or rate)) for intake, (result, _) in zip(intakes, results)]
            shares[tier.name] = {"memory_bytes_per_s": rate, "intake_sum_bytes_per_s": sum(intakes),
                                 "consumers": {core[0]: {"intake_bytes_per_s": intake, "intake_basis": basis,
                                                         "crossing_bytes_per_s": demand[0],
                                                         "result_bytes_per_s": result,
                                                         "result_basis": result_basis or "memory write rate (the "
                                                         "unit states no rate that bounds its results)",
                                                         "write_crossing_bytes_per_s": demand[1]}
                                               for core, intake, basis, demand, (result, result_basis)
                                               in zip(ports, intakes, bases, demands, results)},
                                 "basis": SHARE_BASIS}
        else:
            demands = [(min(rate, _endpoint_bandwidth(effective, core[0]) or rate) if core[0] else rate,
                        min(rate, result or rate)) for core, (result, _) in zip(ports or [(None, None)], results)]
        # A crossing upstream of several consumers carries their streams together,
        # up to what the memory supplies.
        carried, requested = defaultdict(float), defaultdict(float)
        supplied, supply_requests = defaultdict(float), defaultdict(float)
        for core, demand in zip(ports or [(None, None)], demands):
            payload(tier, (*_stages(hw, tier), core), demand, carried)
            commands(tier, core, max(demand), requested)
            payload(tier, (*_stages(hw, tier), core), rate, supplied, max)
            commands(tier, core, rate, supply_requests, max)
        for key, stream in carried.items():
            limits[key] = max(limits[key], min(stream, supplied[key]))
        for key, stream in requested.items():
            request_rates[key] = max(request_rates[key], min(stream, supply_requests[key]))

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
            if style == ASYNC_FIFO:
                for backwards in (False, True):
                    limits[pair, backwards] = max(limits[pair, backwards], effective.link(name).bandwidth_bytes_per_s)
    installed = hw.meta.get("fabric", {})
    bridges = {}
    for key, width in widths.items():
        pair = key[:2]
        control = key[-1] == CONTROL
        descriptor = key[-1] == DESCRIPTOR
        bridge_style = HANDSHAKE if control else style
        if bridge_style == ASYNC_FIFO:
            if descriptor and width > _sampled_fifo_word_bytes():
                raise ValueError(f"{_FIELD}: {width:g} B descriptor at {' ↔ '.join(pair)} needs a measured "
                                 "FIFO word that holds the whole descriptor")
            width = min(width, _sampled_fifo_word_bytes())
        fields = tuple(explicit.get(endpoint, _clock_field(endpoint)) for endpoint in pair)
        for endpoint, field in zip(pair, fields, strict=True):
            # Compiled device and PHY rates describe protocol cadence. Report
            # crossings above the cell evidence as unqualified estimates.
            kind = endpoint.partition(":")[0]
            protocol = endpoint not in explicit and (kind == "device" or
                       (bool(installed) and kind in {"controller", "link", "router", "port"}))
            validate_handoff_clock(clocks[endpoint].ghz, field, protocol=protocol, style=bridge_style)
        frequencies = tuple(clocks[endpoint].ghz for endpoint in pair)
        reverse = next(iter(request_directions[key])) if len(request_directions[key]) == 1 else None
        bridge = sized_handoff(pair, width, 1, *frequencies, style=bridge_style, reverse=reverse,
                               clock_fields=fields)
        if descriptor or control:
            if key in request_rates:
                # Preserve the host issue width when choosing serial service:
                # the requester issues one request per its own clock on each
                # port, so a slower controller lengthens every handshake round
                # without widening the host. It still takes a complete
                # handshake to reuse each lane.
                # A descriptor FIFO serves one word group per cycle of its slower
                # clock, so its lanes cover the request rate at that clock.
                issue = (min(frequencies) if reverse is None or not control else
                         frequencies[1] if reverse else frequencies[0])
                parallel = _stream_lanes(request_rates[key], 1, issue, bridge.saturation_fraction)
                bridge = replace(bridge, parallel_words=parallel, area_mm2=bridge.area_mm2 * parallel,
                                 leakage_w=bridge.leakage_w * parallel, idle_clock_w=bridge.idle_clock_w * parallel)
        else:
            sizing = effective if bridge_style == ASYNC_FIFO else hw
            lanes = tuple(_parallelism(sizing, pair, width, available, clocks, bridge_style,
                                       limits.get((pair, backwards)), bridge.saturation_fraction)
                          for backwards in (False, True))
            parallel = max(lanes)
            if bridge_style == ASYNC_FIFO and lanes[0] != lanes[1]:
                bridge = sized_fifo(pair, width, lanes, *frequencies, clock_fields=fields)
            else:
                bridge = replace(bridge, parallel_words=parallel, area_mm2=bridge.area_mm2 * parallel,
                                 leakage_w=bridge.leakage_w * parallel, idle_clock_w=bridge.idle_clock_w * parallel)
        if stitched and len(key) == len(pair) and f"router:wafer_stitch" in pair:
            wire = "link:wafer_stitch" in pair
            factor = stitched["directed_links"] if wire else len(stitched["reticles"])
            if not wire:
                parallel = min(parallel, max(1, ceil(parallel / factor)))
                bridge = sized_handoff(pair, width, parallel, *frequencies, style=bridge_style, clock_fields=fields)
            bridge = replace(bridge, instances=2 * factor if wire else factor, directions_per_instance=1 if wire else 2,
                             area_mm2=bridge.area_mm2 * factor, leakage_w=bridge.leakage_w * factor,
                             idle_clock_w=bridge.idle_clock_w * factor)
        bridges[key] = bridge
    return bridges


def sized_handoff(pair, width, parallel, *ghz, style=ASYNC_FIFO, reverse=None, clock_fields=None):
    """Characterize installed word storage, active switching and clock service."""
    if style == ASYNC_FIFO:
        return sized_fifo(pair, width, parallel, *ghz, reverse=reverse, clock_fields=clock_fields)
    record = _characterization()
    lower, upper = record["points"]
    reference_clock_sum = sum(1 / (2 * ps * _PS * _HZ) for ps in record["clock_half_periods_ps"])
    scale = (width * _BITS - lower["bits"]) / (upper["bits"] - lower["bits"])

    def interpolate(lo, hi):
        return lo + (hi - lo) * scale

    directions = len(_HANDOFF_DIRECTIONS) if reverse is None else 1
    area = directions * interpolate(lower["area_um2"], upper["area_um2"]) / 1e6
    leak = directions * interpolate(lower["busy"]["leakage_w"], upper["busy"]["leakage_w"])
    idle = (directions * interpolate(lower["idle"]["dynamic_w"], upper["idle"]["dynamic_w"])
            * sum(ghz) / reference_clock_sum)
    energy = interpolate(lower["incremental_pj_per_word"], upper["incremental_pj_per_word"])
    return Bridge(pair, width, parallel, area * parallel, leak * parallel, idle * parallel, energy, *ghz,
                  directions_per_instance=directions, reverse=reverse)


@lru_cache
def clock_gate():
    """Characterized Nangate45 integrated clock-gating cell that gates one FIFO lane clock."""
    return json.loads(resource_path("data", "openroad", "nangate45_clock_gate.json").read_text())


def sized_fifo(pair, width, parallel, *ghz, reverse=None, clock_fields=None):
    """Size independent FIFO lanes using isolated routed evidence as the reference.

    ``parallel`` is one lane count for every installed direction, or a
    (forward, reverse) pair when the two directions carry different streams.
    """
    fields = clock_fields if clock_fields is not None else tuple(map(_clock_field, pair))
    for field, frequency in zip(fields, ghz, strict=True):
        validate_handoff_clock(frequency, field, style=ASYNC_FIFO)
    try:
        stages = synchronizer_stages(*ghz)
    except ValueError as err:
        # The reliability model uses the faster clock for capture and transitions.
        field = fields[ghz.index(max(ghz))]
        raise ValueError(f"{field}: {err}") from err
    depth = fifo_depth(*ghz, stages=stages)
    directions = (False, True) if reverse is None else (reverse,)
    physical_bits = pulp_fifo.max_word_bits()
    if not 0 < width * _BITS <= physical_bits:
        raise ValueError(f"{pulp_fifo.FIELD}: no routed FIFO lane holds the {width:g} B word")
    clocks = tuple(ghz[::-1] if backwards else ghz for backwards in directions)
    timing = tuple(pulp_fifo.timing_point(physical_bits, depth, stages, *clock) for clock in clocks)
    power = tuple(pulp_fifo.estimate_lane(depth, stages, *clock) for clock in clocks)
    gate = clock_gate()
    # One gating cell on the writer clock and one on the reader clock of every lane direction.
    gate_hz = tuple(sum(clock) * _HZ for clock in clocks)
    lanes = tuple(parallel) if isinstance(parallel, tuple) else (parallel,) * len(directions)
    if len(lanes) != len(directions):
        raise ValueError(f"{pulp_fifo.FIELD}: give one lane count per installed FIFO direction")
    area = sum((row.cell_area_um2 + 2 * gate["area_um2"]) * count for row, count in zip(power, lanes)) / 1e6
    leakage = sum((row.leakage_w + 2 * gate["leakage_w"]) * count for row, count in zip(power, lanes))
    # Gated lanes keep only the gating cells' clock pins switching at their source clocks.
    dynamic = sum(gate["gated_fj_per_cycle"] * 1e-15 * hz * count for hz, count in zip(gate_hz, lanes))
    # A lane clock runs only while its lane holds a word: one group interval per carried word.
    enabled_gate = (gate["enabled_fj_per_cycle"] - gate["gated_fj_per_cycle"]) * 1e-15
    interval = _fifo_group_seconds(min(ghz), min(row.ready_fraction if row else pulp_fifo.sampled_ready_fraction()
                                                 for row in timing))
    word_pj = max((row.dynamic_w + enabled_gate * hz) * interval / _PS for row, hz in zip(power, gate_hz))
    if all(timing):
        constrained = tuple(1000 / period for period in
                            (timing[0].point.write_period_ps, timing[0].point.read_period_ps))
    else:
        constrained = None
    return Bridge(pair, width, max(lanes), area, leakage, dynamic, word_pj, *ghz, style=ASYNC_FIFO,
                  directions_per_instance=len(directions), depth=depth, sync_stages=stages,
                  mapped_fifo_bits=physical_bits, mapped_fifo_clock_limits=constrained,
                  saturation_fraction=min(row.ready_fraction if row else pulp_fifo.sampled_ready_fraction()
                                          for row in timing),
                  reverse=reverse, routed_fifo=timing, fifo_power=power,
                  lanes=lanes if len(set(lanes)) > 1 else None)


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
    style = installed_crossing(hw)
    fields = {}
    for endpoint, ghz in stages:
        external = endpoint.startswith("link:")
        field = f"links.{adapter.name}.transfer_clock_ghz" if external else _clock_field(endpoint)
        fields[endpoint] = field
        validate_handoff_clock(ghz, field, style=style, protocol=external and remote_protocol)
    bridges = []
    for (source, source_ghz), (target, target_ghz) in zip(stages, stages[1:]):
        width_bytes = min(width, _sampled_fifo_word_bytes()) if style == ASYNC_FIFO else width
        bridge = sized_handoff((source, target), width_bytes, 1, source_ghz, target_ghz, style=style,
                               clock_fields=(fields[source], fields[target]))
        parallel = (_stream_lanes(adapter.bandwidth_bytes_per_s, width_bytes, min(source_ghz, target_ghz),
                                  bridge.saturation_fraction) if style == ASYNC_FIFO else 1)
        bridges.append(replace(bridge, parallel_words=parallel, area_mm2=bridge.area_mm2 * parallel,
                               leakage_w=bridge.leakage_w * parallel, idle_clock_w=bridge.idle_clock_w * parallel))
    return tuple(bridges)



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
    effective = replace(hw, compute=tuple(cores), memory=tuple(levels), links=links)
    if assertions:
        effective = assertions.compiled_links(effective)
    shares = {}
    bridges = _bridges(hw, clocks, available, explicit, crossing_style(definition), effective=effective,
                       shares=shares)
    if bridges and hw.package.static_power_w is not None:
        raise ValueError(f"{_FIELD}: handoff leakage needs component power, independent of package.static_power_w")
    if bridges:
        fabric = hw.meta.get("fabric", {})
        topology = fabric.get("memory", {})
        dies = fabric.get("dies", ())
        if dies:
            logic, = (die for die in dies if die["role"] == "logic")
            areas = defaultdict(float)
            for key, bridge in bridges.items():
                pair = bridge.endpoints
                # Register handoffs at the consumer of a cross-die route.
                # A same-host controller/device handoff belongs to that host.
                hosts = {topology[name]["host"] for endpoint in pair
                         for kind, _, name in (endpoint.partition(":"),)
                         if kind in {"memory", "device", "controller"} and name in topology}
                host = next(iter(hosts)) if len(hosts) == 1 and all(
                    endpoint.startswith(("memory:", "device:", "controller:")) for endpoint in pair
                ) else logic["name"]
                bridges[key] = replace(bridge, host=host, on_logic_die=host == logic["name"])
                areas[host] += bridge.area_mm2
            for die in dies:
                budget = die["placement_budget"]
                used = areas[die["name"]]
                if budget["die_used_mm2"] + used > die["area_mm2"]:
                    raise ValueError(f"{_FIELD}: clock handoffs need {used:g} mm² on {die['name']}, which has "
                                     f"{die['area_mm2'] - budget['die_used_mm2']:g} mm² left of its {die['area_mm2']:g} mm²; "
                                     "declare a four_phase_handshake crossing, fewer clock domains, or a larger die")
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
                   meta={**hw.meta, "_clock_domains": clocks, "_clock_bridges": bridges, "_memory_consumer_shares": shares,
                         "_clock_definition": deepcopy(assertions.definition if assertions else definition),
                         "_clock_logic_domains": frozenset(clock.domain for resource, clock in clocks.items()
                                                           if resource.startswith("compute:"))}).validate()


def clock_side(hw, resource, default):
    """Select the throttle factor for an explicitly grouped resource."""
    clocks = hw.meta.get("_clock_domains")
    if not clocks or resource not in clocks:
        return default
    return "logic" if clocks[resource].domain in hw.meta["_clock_logic_domains"] else "memory"


def compute_handoff(hw, source, target, volume, *, flows=None):
    """Count one directional, typed transfer between two installed compute ports."""
    endpoints = (f"compute:{source}", f"compute:{target}")
    pair = tuple(sorted(endpoints))
    bridge = hw.meta.get("_clock_bridges", {}).get(pair)
    if not (bridge and volume):
        return {}
    words = ceil(volume / bridge.word_bytes)
    if flows is not None and bridge.style == ASYNC_FIFO:
        flows.append(FIFOFlow(None, (FIFOLeg(pair, endpoints != pair, ceil(words / bridge.lane_count(endpoints != pair)),
                                            words=words),)))
    return {pair: words}


def clocked_memory_port(hw, tier):
    clocks = hw.meta.get("_clock_domains", {})
    return any(resource in clocks for resource, _ in _stages(hw, tier))


def _descriptor_window(hw, tier):
    window = hw.meta.get("fabric", {}).get("memory", {}).get(tier.name, {}).get("read_window", {})
    if (window.get("transaction_bytes") == _descriptor_granule(tier)
            and window.get("minimum_outstanding_transactions", 0) > 0
            and window.get("nominal_round_trip_s", 0) > 0):
        return window
    return {}


def handoffs(hw, access, units=(), *, flows=None, posted_reads=True):
    """Word energy and separately directed timing for payload routes."""
    bridges = hw.meta.get("_clock_bridges")
    if not bridges or not access:
        return {}
    clocks = hw.meta["_clock_domains"]
    core = next((f"compute:{name}" for name in units if f"compute:{name}" in clocks), None)
    if core is None:
        core = _transport_endpoint(hw)
    work = defaultdict(int)
    levels = {tier.name: tier for tier in hw.memory}
    # Separate tiers may share the host issue port. The schedule has no
    # relative offsets for their reads, so only a single tier can post here.
    posted_reads = posted_reads and sum(bool(_descriptor_granule(tier)) and
                                        any(item.bytes for item in access.get(tier.name, {}).values())
                                        for tier in hw.memory) == 1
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

    def data_words(tier, stages, traffic, carrier):
        declared = _declared_controller_handoff(tier, stages, clocks)
        pairs = [(endpoints, tuple(sorted(endpoints)), index)
                 for endpoints, index in _pairs(stages, clocks, directed=True)]
        pairs = [(endpoints, pair, index) for endpoints, pair, index in pairs
                 if pair in bridges and pair != declared and not _paid_bus(hw, pair, clocks)]
        for useful, device in traffic:
            route = ([], [])
            for endpoints, pair, index in pairs:
                bridge = bridges[pair]
                if (controller_burst_bytes(tier) and endpoints[0] in
                        (f"device:{tier.name}", f"memory:{tier.name}")) or (
                        index is not None and is_dram_attachment(tier, index)):
                    carried = device
                elif index is not None:
                    carried = serial_sector_bytes(hw, tier, link_path(tier)[index], useful)
                else:
                    carried = useful
                for direction, amount in enumerate(carried):
                    words = ceil(amount / bridge.word_bytes)
                    if not words:
                        continue
                    work[pair] += words
                    if flows is not None and bridge.style == ASYNC_FIFO:
                        reverse = (endpoints != pair) ^ bool(direction)
                        route[direction].append(FIFOLeg(pair, reverse, ceil(words / bridge.lane_count(reverse)), words=words))
            if flows is not None:
                for direction, legs in enumerate(route):
                    if legs:
                        flows.append(FIFOFlow(carrier, tuple(reversed(legs)) if direction else tuple(legs)))

    for tier in hw.memory:
        tensors = access.get(tier.name)
        if not tensors:
            continue
        tier_owner = f"compute:{tier.owner}"
        endpoint = (tier_owner if tier_owner in clocks else core, None)
        burst = _descriptor_granule(tier)
        granule = burst or _access_granule(tier)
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
            data_words(tier, route, visits, f"memory:{tier.name}")
        route = tuple((key, reverse) for key, reverse in _command_crossings(hw, tier, endpoint, clocks)
                      if key in bridges)
        if route:
            reads = sum(ceil(wire.read_bytes / granule) for _, wire in traffic)
            writes = sum(ceil(wire.write_bytes / granule) for _, wire in traffic) if burst or tier.dram_timing else 0
            for key, _ in route:
                if reads or writes:
                    work[key] += reads + writes
            if flows is not None:
                can_post = posted_reads and not writes and _descriptor_window(hw, tier)
                for transactions, posted in ((reads, reads if can_post else 0), (writes, 0)):
                    if not transactions:
                        continue
                    legs = tuple(FIFOLeg(key, reverse, ceil(transactions / bridges[key].lane_count(reverse)),
                                         words=transactions)
                                 for key, reverse in reversed(route) if bridges[key].style == ASYNC_FIFO)
                    if legs:
                        flows.append(FIFOFlow(f"memory:{tier.name}", legs, descriptor=True, posted_reads=posted))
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


def stitch_carrier_windows(transfers, repeats=1):
    """Yield packet batches in traversal order, with repeated batches compressed."""
    for transfer in transfers:
        if not transfer.recipe or not repeats:
            continue
        kind, first, second = transfer.recipe
        if kind == "repeat":
            yield from stitch_carrier_windows((first,), repeats * second)
        elif kind == "sequence":
            yield from stitch_carrier_windows((first, second), repeats)
        else:
            yield transfer, repeats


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


_STITCH_SCHEDULE_LIMIT = 4096
_STITCH_SCHEDULES = {}


def stitch_fifo_times(hw, transfers, logic, memory, *, scale=None):
    """Reprice packet trees with directed launch and capture at each physical port."""
    from noblewoods.marginal_trace import maximum
    from noblewoods.wafer import WaferTraffic

    name = "wafer_stitch"
    work = hw.meta["_clock_bridges"]
    windows = tuple(stitch_carrier_windows(transfers))
    if not windows:
        return {}, ()
    # The compiler orders these stages from the physical medium toward the bank.
    paths = tuple((tuple(sorted(endpoints)), endpoints == tuple(sorted(endpoints)), f"link:{name}" in endpoints)
                  for endpoints, _ in _pairs(_network_stages(hw, name), hw.meta["_clock_domains"], directed=True)
                  if (bridge := work.get(tuple(sorted(endpoints)))) is not None and bridge.style == ASYNC_FIFO)
    if not paths:
        return {}, ()
    wafer = WaferTraffic(hw)
    tick = (wafer.period_s or 1.0)
    scale = scale or {}
    extra = defaultdict(float)

    def crossing(pair, outgoing_reverse, wire_side):
        bridge = work[pair]
        clocks = _bridge_factors(hw, bridge, logic, memory)
        factor = scale.get(bridge_component(pair), 1.0) * memory / tick
        return (bridge.word_bytes, bridge.parallel_words, bridge.seconds(*clocks), factor,
                bridge.latency(*clocks, reverse=outgoing_reverse) * factor,
                bridge.latency(*clocks, reverse=not outgoing_reverse) * factor, wire_side)

    crossings = tuple(crossing(*path) for path in paths)

    def packet_timing(active):
        def timing(origin, consumers, size, tree, duration, hop):
            launch = capture = send = receive = 0.0
            for word_bytes, parallel_words, seconds, factor, outgoing, incoming, wire_side in active:
                groups = ceil(ceil(size / word_bytes) / parallel_words)
                duration = maximum(duration, groups * seconds * factor)
                if wire_side:
                    launch += outgoing
                    capture += incoming
                else:
                    send += outgoing
                    receive += incoming
            ready = {origin: send}
            offsets = [(("bank", origin, "send"), 0.0)] if send else []
            for edge, _ in sorted(tree, key=lambda row: row[1]):
                wire_start = ready[edge[0]] + launch
                offsets.append((edge, wire_start))
                ready[edge[1]] = wire_start + hop + capture
            sinks = tuple(dict.fromkeys(target for target in consumers if target != origin))
            if receive:
                offsets.extend((("bank", target, "receive"), ready[target]) for target in sinks)
            arrival = maximum(ready[target] + receive for target in sinks)
            return duration, arrival, offsets
        return timing

    # Add boundary types in physical stage order to attribute only their
    # incremental contribution to the batch's critical completion time.
    # Kernels repeat packet batches under the same crossing timing; plain
    # numbers determine the schedule, so equal inputs share one result.
    route = (tuple(wafer.nodes), wafer.period_s, wafer.latency_s, wafer.bandwidth)
    memo = all(type(value) in (int, float, bool) for value in (*route[1:], *(v for row in crossings for v in row)))
    for transfer, repeats in windows:
        _, packets, ordered_ejection = transfer.recipe
        elapsed = transfer.seconds
        shared = memo and all(type(size) in (int, float) for _, _, size in packets)
        for index, (pair, _, _) in enumerate(paths, 1):
            key = (route, packets, ordered_ejection, crossings[:index]) if shared else None
            seconds = _STITCH_SCHEDULES.get(key) if shared else None
            if seconds is None:
                seconds = wafer._schedule_links(packets, ordered_ejection=ordered_ejection,
                                                crossing_timing=packet_timing(crossings[:index])).seconds
                if shared:
                    if len(_STITCH_SCHEDULES) >= _STITCH_SCHEDULE_LIMIT:
                        _STITCH_SCHEDULES.clear()
                    _STITCH_SCHEDULES[key] = seconds
            next_elapsed = maximum(elapsed, seconds)
            extra[bridge_component(pair)] += (next_elapsed - elapsed) * repeats / memory
            elapsed = next_elapsed
    reservations = tuple((bridge_component(pair), reverse) for pair, _, _ in paths for reverse in (False, True))
    return dict(extra), reservations


# These are operation operands, before the one returned result. An
# out-of-domain issue sends its complete operand tuple to the remote unit.
_OPERANDS = {
    **dict.fromkeys(("exp", "exp2", "sqrt", "rsqrt", "recip", "convert", "abs", "neg", "log",
                     "log2", "tanh", "sigmoid"), len(("value",))),
    **dict.fromkeys(("add", "sub", "mul", "div", "max", "min", "compare", "reduce"), len(("left", "right"))),
    **dict.fromkeys(("fma", "select"), len(("first", "second", "addend"))),
    # vector_recipes "rotate": out = a × b − c × d, a pair-rotation step.
    "rotate": len(("a", "b", "c", "d")),
}


def vector_handoffs(hw, owner, target, op, *, flows=None):
    endpoints = (f"compute:{owner}", f"compute:{target}")
    pair = tuple(sorted(endpoints))
    bridge = hw.meta.get("_clock_bridges", {}).get(pair)
    if bridge is None:
        return {}
    word = bridge.word_bytes * _BITS
    bits = FORMAT_BITS[op.compute_fmt]
    operands = results = 0
    for operation, count in op.vector_ops.items():
        if operation not in _OPERANDS:
            raise ValueError(f"{_FIELD}: vector operation {operation!r} needs a typed crossing operand count")
        operands += ceil(count * _OPERANDS[operation] * bits / word)
        results += ceil(count * bits / word)
    if flows is not None and bridge.style == ASYNC_FIFO and operands:
        flows.extend(FIFOFlow(None, (FIFOLeg(pair, reverse, ceil(words / bridge.lane_count(reverse)), words=words),))
                     for words, reverse in ((operands, endpoints != pair), (results, endpoints == pair)))
    return {pair: operands + results}


@dataclass(frozen=True)
class FIFOLeg:
    pair: tuple[str, ...]
    reverse: bool
    groups: int
    words: int | None = None
    stripes: int = 1

    def lane_demands(self, parallel_words):
        """Word totals for each lane in a packed visit, excluding padded slots."""
        if self.words is None:
            raise ValueError(f"{_FIELD}.crossing: FIFO visit needs an exact word count")
        groups, tail = divmod(self.words, parallel_words)
        if self.groups != (groups + bool(tail)) * self.stripes:
            raise ValueError(f"{_FIELD}.crossing: FIFO visit word and service counts disagree")
        return tuple((groups + (index < tail)) * self.stripes for index in range(parallel_words))


@dataclass(frozen=True)
class FIFOFlow:
    carrier: str | None
    legs: tuple[FIFOLeg, ...]
    repeats: int = 1
    round_key: int | None = None
    descriptor: bool = False
    posted_reads: int = 0
    continuous_carrier: bool = False
    member_phase: tuple[int, int] | None = None

    @property
    def carrier_window(self):
        return self.carrier if self.round_key is None else (self.carrier, self.round_key)


def kernel_handoffs(hw, kernel, *, flows=None):
    # Ordered memory phases own their visits. The parent owns network traffic.
    work = defaultdict(int, kernel.compute_handoffs)
    if not kernel.ordered_memory and not kernel.clock_memory_routed:
        owners = (kernel.clock_owner,) if kernel.clock_owner else kernel.units
        for pair, words in handoffs(hw, kernel.access, owners, flows=flows).items():
            work[pair] += words
    bridges = hw.meta["_clock_bridges"]
    rounds = {pair: ceil(words / bridges[pair].parallel_words) for pair, words in work.items()}
    for index, (physical, payload, repeats, stripes, occupied_s) in enumerate(kernel.clock_collectives):
        pairs = link_handoffs(hw, physical, payload, payload)
        paths = ([], [])
        for endpoints, _ in _pairs(_network_stages(hw, physical), hw.meta["_clock_domains"], directed=True):
            pair = tuple(sorted(endpoints))
            if pair not in pairs:
                continue
            words = pairs[pair]
            bridge = bridges[pair]
            work[pair] += words * repeats * (stripes if occupied_s is not None else 1)
            if flows is not None and bridge.style == ASYNC_FIFO:
                words_per_stripe = ceil(payload / bridge.word_bytes)
                groups = ceil(words_per_stripe / bridge.parallel_words) * stripes
                rounds[pair] = rounds.get(pair, 0) + groups * repeats
                for direction in (0, 1):
                    paths[direction].append(FIFOLeg(pair, (endpoints != pair) ^ bool(direction), groups,
                                                   words=words_per_stripe, stripes=stripes))
            else:
                rounds[pair] = rounds.get(pair, 0) + ceil(words / bridge.parallel_words) * repeats * stripes
        if flows is not None:
            carrier = f"link:{physical}"
            flows.extend(FIFOFlow(carrier, tuple(reversed(legs)) if direction else tuple(legs), repeats, index)
                         for direction, legs in enumerate(paths) if legs)
    if kernel.wafer_transfers:
        windows = (stitch_carrier_windows(kernel.wafer_transfers) if flows is not None
                   else ((transfer, 1) for transfer in kernel.wafer_transfers))
        for transfer, repeats in windows:
            for pair, (words, groups) in stitch_handoffs(hw, "wafer_stitch", transfer).items():
                work[pair] += words * repeats
                rounds[pair] = rounds.get(pair, 0) + groups * repeats
    return {pair: (words, rounds[pair]) for pair, words in work.items()}


def _bridge_factors(hw, bridge, logic, memory):
    return tuple(logic if clock_side(hw, endpoint, "memory") == "logic" else memory
                 for endpoint in bridge.endpoints)


def charges(hw, work, logic=_NOMINAL_FACTOR, memory=_NOMINAL_FACTOR, *, scale=None, timing_only=False):
    bridges = hw.meta.get("_clock_bridges", {})
    counts = {pair: demand if isinstance(demand, tuple) else (demand, ceil(demand / bridges[pair].parallel_words))
              for pair, demand in work.items()}
    scale = scale or {}
    return {bridge_component(pair): (
                scale.get(bridge_component(pair), 1.0) * (groups * bridge.seconds(*factors) + bridge.latency(*factors)),
                None if timing_only else bridge.word_energy_j(words))
            for pair, (words, groups) in counts.items() if words
            for bridge in (bridges[pair],)
            for factors in (_bridge_factors(hw, bridge, logic, memory),)}


def fifo_stream_times(hw, flows, carriers, logic=1.0, memory=1.0, *, scale=None, separate_startup=False):
    """Price route fills and directed resources at their own carrier boundary.

    Concurrent routes share a carrier window. Each directed FIFO serves its
    own word groups. Dependent rounds each have their own carrier window and
    fill. Direct operand and result paths complete in sequence. A materialized
    endpoint can request startup as a separate term outside carrier completion.
    """
    from noblewoods.marginal_trace import maximum

    bridges = hw.meta["_clock_bridges"]
    scale = scale or {}
    fills = defaultdict(list)
    loads = defaultdict(dict)
    direct = defaultdict(float)
    descriptors = []
    for flow in flows:
        if flow.descriptor:
            descriptors.append(flow)
            continue
        arrival = {}
        intervals = {}
        for leg in flow.legs:
            bridge = bridges[leg.pair]
            component = bridge_component(leg.pair)
            factor = scale.get(component, 1.0)
            clocks = _bridge_factors(hw, bridge, logic, memory)
            fill = bridge.latency(*clocks, reverse=leg.reverse)
            arrival[component] = arrival.get(component, 0.0) + factor * fill * flow.repeats
            interval = factor * leg.groups * bridge.seconds(*clocks) * flow.repeats
            intervals[component] = interval
            if flow.carrier is not None:
                pipe = hw.links.get(flow.carrier.removeprefix("link:")) if flow.carrier.startswith("link:") else None
                direction = (component, None if pipe and pipe.shared_directions else leg.reverse)
                carrier_load = loads[flow.carrier_window]
                carrier_load[direction] = carrier_load.get(direction, 0.0) + interval
        if flow.carrier is None:
            for component, seconds in arrival.items():
                direct[component] += seconds
            for leg in flow.legs:
                component = bridge_component(leg.pair)
                bridge = bridges[leg.pair]
                first_group = scale.get(component, 1.0) * bridge.seconds(*_bridge_factors(hw, bridge, logic, memory))
                direct[component] += maximum(0.0, intervals[component] - first_group * flow.repeats)
        else:
            fills[flow.carrier_window].append(arrival)
    extra = defaultdict(lambda: defaultdict(float))
    for window, candidates in fills.items():
        carrier = window[0] if isinstance(window, tuple) else window
        arrival = max(candidates, key=lambda row: sum(row.values()))
        for component, seconds in arrival.items():
            if separate_startup:
                direct[component] += seconds
            else:
                extra[carrier][component] += seconds
        (component, _), service = max(loads[window].items(), key=lambda row: row[1])
        extra[carrier][component] += maximum(0.0, service - carriers.get(window, 0.0))
    for flow in descriptors:
        arrival, service = {}, {}
        for leg in flow.legs:
            bridge = bridges[leg.pair]
            component = bridge_component(leg.pair)
            factor = scale.get(component, 1.0)
            clocks = _bridge_factors(hw, bridge, logic, memory)
            arrival[component] = factor * bridge.latency(*clocks, reverse=leg.reverse)
            service[component] = factor * (leg.groups - 1) * bridge.seconds(*clocks)
            direct[component] += arrival[component]
        if not flow.posted_reads or flow.carrier_window not in carriers:
            for component, seconds in service.items():
                direct[component] += seconds
            continue
        from noblewoods.mappers.base import level_by_name

        tier = level_by_name(hw, flow.carrier.removeprefix("memory:"))
        window = _descriptor_window(hw, tier)
        component = max(service, key=service.get)
        return_fill = max((sum(row.values()) for row in fills[flow.carrier_window]), default=0.0)
        reuse = window["nominal_round_trip_s"] / min(logic, memory) + sum(arrival.values()) + return_fill
        credit_service = ((flow.posted_reads - 1) // window["minimum_outstanding_transactions"]) * reuse
        payload_service = max(loads[flow.carrier_window].values(), default=0.0)
        carrier_service = maximum(carriers[flow.carrier_window], payload_service)
        direct[component] += maximum(0.0, maximum(service[component], credit_service) - carrier_service)
    return extra, dict(direct)


def bridge_component(key):
    endpoints = " ↔ ".join(key[:2])
    return COMPONENT_PREFIX + endpoints + (f" ({key[-1]})" if len(key) > 2 else "")


def read_handoff_rates(hw, tier, owner):
    """Sustained useful throughput and CDC startup at one full read transaction."""
    from noblewoods.mappers.base import LevelTraffic

    size = _descriptor_granule(tier) or _access_granule(tier)
    if not size:
        return {}
    flows = []
    work = handoffs(hw, {tier.name: {"read": LevelTraffic(read_bytes=size)}}, (owner,), flows=flows)
    if not work:
        return {}
    bridges = hw.meta["_clock_bridges"]
    serial, payload, descriptor = 0.0, 0.0, 0.0
    startup = sum(bridges[key].seconds() for key in work if bridges[key].style != ASYNC_FIFO)
    for key, words in work.items():
        bridge = bridges[key]
        interval = words * bridge.seconds() / bridge.parallel_words
        if bridge.style != ASYNC_FIFO:
            serial += interval
        elif key[-1] != DESCRIPTOR:
            payload = max(payload, interval)
    window = {}
    for flow in flows:
        startup += sum(bridges[leg.pair].latency(reverse=leg.reverse) for leg in flow.legs)
        if flow.descriptor:
            intervals = [bridges[leg.pair].seconds() * work[leg.pair] / bridges[leg.pair].parallel_words
                         for leg in flow.legs]
            descriptor = max(intervals)
            if flow.posted_reads:
                window = _descriptor_window(hw, tier)
            else:
                serial += sum(intervals)
                descriptor = sum(intervals)
    # All flow fills, including the returning payload, hold a read credit.
    window_interval = ((window["nominal_round_trip_s"] + startup) / window["minimum_outstanding_transactions"]
                       if window else 0.0)
    service = serial + max(payload, descriptor if window_interval else 0.0, window_interval)
    return {"effective_bytes_per_s": size / service, "first_read_crossing_s": startup,
            **({"payload_bytes_per_s": size / payload} if payload else {}),
            **({"descriptor_payload_bytes_per_s": size / descriptor} if descriptor else {}),
            **({"read_window_bytes_per_s": size / window_interval} if window_interval else {})}


def memory_handoff_service(hw, access, work, flows, priced, service, *, logic=1.0, memory=1.0, scale=None):
    """Apply the scheduled FIFO and serialized crossing terms to a memory probe."""
    from noblewoods.mappers.base import level_by_name

    bridges = hw.meta.get("_clock_bridges", {})
    for pair in work:
        if bridges[pair].style != ASYNC_FIFO:
            component = bridge_component(pair)
            service[component] = priced[component][0]
    if not flows:
        return
    carriers = {}
    for name in access:
        tier = level_by_name(hw, name)
        key = f"memory:{name}"
        resources = (key, *(f"link:{link}" for link in link_path(tier)))
        carriers[key] = max(service.get(resource, 0.0) for resource in resources)
    extras, direct = fifo_stream_times(hw, flows, carriers, logic, memory, scale=scale, separate_startup=True)
    for carrier, row in extras.items():
        service[carrier] = carriers[carrier] + sum(row.values())
    for component, seconds in direct.items():
        service[component] = service.get(component, 0.0) + seconds


def service_basis(style):
    """The word-service statement each crossing style reports beside its sensitivity."""
    if style == ASYNC_FIFO:
        return ("PULP Gray-pointer FIFO with destination spill register. Stream interval uses the slower clock "
                "and the sampled saturation factor. First arrival uses the receiving clock.")
    return "Six periods per side for four-phase request and acknowledgement assertion and release"


def power_basis(style):
    if style == ASYNC_FIFO:
        return pulp_fifo.POWER_BASIS
    return _handshake_source()


def handoff_evidence(bridge):
    fifo = bridge.style == ASYNC_FIFO
    limits = bridge.mapped_fifo_clock_limits
    ceiling = (min(limits) if limits else None) if fifo else cell_clock_limit_ghz()
    directions = (False, True) if bridge.reverse is None else (bridge.reverse,)
    endpoint_limits = (ceiling, ceiling)
    if fifo and limits:
        endpoint_limits = limits[::-1] if bridge.reverse else limits
    directional_timing, directional_power = [], []
    if fifo:
        for index, reverse in enumerate(directions):
            source, target = bridge.endpoints[::-1] if reverse else bridge.endpoints
            row = bridge.routed_fifo[index] if bridge.routed_fifo else None
            receipt = {"status": "analytical estimate"}
            if row is not None:
                receipt = {"status": "isolated routed timing constraints",
                           "writer_limit_ghz": 1000 / row.point.write_period_ps,
                           "reader_limit_ghz": 1000 / row.point.read_period_ps,
                           "timing_sha256": row.timing_sha256,
                           "routed_database_sha256": row.point.routed_database_sha256,
                           "write_period_ps": row.point.write_period_ps, "read_period_ps": row.point.read_period_ps}
            directional_timing.append({"source": source, "destination": target,
                                       "fill_latency_s": bridge.latency(reverse=reverse),
                                       **receipt})
            if bridge.fifo_power:
                estimate = bridge.fifo_power[index]
                directional_power.append({
                    "source": source, "destination": target, "reference_periods_ps": estimate.reference_periods_ps,
                    "writer_reader_edge_rate_scale": estimate.edge_rate_scale,
                    "geometry_scale": estimate.geometry_scale, "dynamic_w_per_lane": estimate.dynamic_w,
                    "leakage_w_per_lane": estimate.leakage_w,
                })
    return {
        "kind": "default_assumption",
        "source_class": "local_characterization",
        "source": _FIFO_SOURCE if fifo else _handshake_source(),
        "scope": pulp_fifo.SCOPE if fifo else ESTIMATE_SCOPE,
        "cell_clock_limit_ghz": ceiling,
        "style": bridge.style,
        **({"fifo_depth": bridge.depth, "synchronizer_stages": bridge.sync_stages,
            "mapped_fifo_bits": bridge.mapped_fifo_bits, "saturation_fraction": bridge.saturation_fraction,
            "directional_timing": directional_timing,
            **({"enabled_power_basis": power_basis(ASYNC_FIFO), "directional_power_estimates": directional_power,
                "enabled_dynamic_w": bridge.idle_clock_w} if directional_power else {}),
            "fill_latency_s": bridge.latency(reverse=bridge.reverse)} if fifo else
           {"service_cycles_each_side": _HANDOFF_CYCLES}),
        "width_extrapolated": bridge.width_extrapolated,
        "unqualified_endpoint_clocks": {
            endpoint: ghz for endpoint, ghz, limit in zip(
                bridge.endpoints, (bridge.source_ghz, bridge.destination_ghz), endpoint_limits)
            if limit is not None and ghz > limit
        },
    }


def report_domains(hw, effective=None, minimum=None, binding=(), *, logic=(_NOMINAL_FACTOR, _NOMINAL_FACTOR),
                   memory=_NOMINAL_FACTOR, energy=None, step_s=None, tree_charge=None, use_static=True,
                   enabled_clock_factor=_NOMINAL_FACTOR):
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
    handshake_limits = [cell_clock_limit_ghz() for bridge in handoffs.values() if bridge.style == HANDSHAKE]
    scope = ({"estimate_scope": ESTIMATE_SCOPE, "cell_clock_limit_ghz": min(handshake_limits)}
             if handshake_limits else {})
    summary = {"domains": domains, **scope, **({"placed_bus_handoffs": buses} if buses else {}), "crossings": []}
    if shared := hw.meta.get("_memory_consumer_shares"):
        summary["memory_consumer_shares"] = deepcopy(shared)
    from noblewoods.derivations.clock_tree import domain_distribution

    summary["distribution"] = domain_distribution(hw)
    if tree_charge and summary["distribution"]:
        summary["distribution"]["charged"] = True
        summary["distribution"]["charged_energy"] = tree_charge
    return report_domain_crossings(hw, summary, energy=energy, step_s=step_s, use_static=use_static,
                                   enabled_clock_factor=enabled_clock_factor)


def report_domain_crossings(hw, summary, *, energy, step_s, use_static, enabled_clock_factor=_NOMINAL_FACTOR):
    if not summary:
        return summary
    crossings = [
        {**handoff_evidence(bridge),
         "endpoints": bridge.endpoints, "word_bytes": bridge.word_bytes, "area_mm2": bridge.area_mm2,
         **({"traffic": key[-1], "component": bridge_component(key),
             "destination": bridge.endpoints[0 if bridge.reverse else 1] if bridge.reverse is not None else None}
            if len(key) > 2 else {}),
         **({"descriptors_per_s": bridge.parallel_words / bridge.seconds()} if key[-1] == DESCRIPTOR else {}),
         "leakage_w": bridge.leakage_w,
         "idle_clock_w": bridge.idle_clock_w * enabled_clock_factor,
         "energy_pj_per_word": bridge.send_pj,
         **({"enabled_dynamic_w": bridge.idle_clock_w * enabled_clock_factor,
             "enabled_energy_j_per_rank": (
                 (bridge.leakage_w + bridge.idle_clock_w * enabled_clock_factor) * step_s if use_static else 0.0)}
            if bridge.fifo_power and step_s is not None else {}),
         **({"enabled_clock_factor": enabled_clock_factor} if enabled_clock_factor != _NOMINAL_FACTOR else {}),
         "host": bridge.host, "on_logic_die": bridge.on_logic_die, "instances": bridge.instances,
         "directions_per_instance": bridge.directions_per_instance,
         "parallel_words": bridge.parallel_words,
         # Lanes per installed direction, each sized to its own stream.
         "lanes_by_direction": {" -> ".join(bridge.endpoints[1::-1] if reverse else bridge.endpoints[:2]):
                                bridge.lane_count(reverse)
                                for reverse in ((False, True) if bridge.reverse is None else (bridge.reverse,))},
         "bytes_per_s": bridge.parallel_words * bridge.word_bytes / bridge.seconds(),
         "service_s_per_word": bridge.seconds()}
        for key, bridge in hw.meta["_clock_bridges"].items()]
    summary = {**summary, "crossings": crossings}
    if energy is not None:
        from noblewoods.derivations.clock_tree import crossing_energy_by_domain

        priced_crossings = [row for row in crossings if row["energy_pj_per_word"] is not None]
        summary["crossing_energy_by_domain"] = crossing_energy_by_domain(
            {**summary, "crossings": priced_crossings}, energy, step_s, use_static=use_static)
    return summary


def format_fifo_estimate(bridge):
    for timing, power in zip(bridge.get("directional_timing", ()), bridge.get("directional_power_estimates", ())):
        write_ps, read_ps = power["reference_periods_ps"]
        writer, reader = power["writer_reader_edge_rate_scale"]
        yield (f"{timing['source']} → {timing['destination']} · {timing['status']} · "
               f"power reference {write_ps}/{read_ps} ps · writer/reader rate scales {writer:g}/{reader:g} · "
               f"geometry scale {power['geometry_scale']:g}.")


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
    for name, share in summary.get("memory_consumer_shares", {}).items():
        consumers = ", ".join(f"{endpoint} intake {row['intake_bytes_per_s']:g} B/s ({row['intake_basis']}) → crossing {row['crossing_bytes_per_s']:g} B/s; "
                              f"results {row['result_bytes_per_s'] or row['write_crossing_bytes_per_s']:g} B/s ({row['result_basis']}) → write crossing {row['write_crossing_bytes_per_s']:g} B/s"
                              for endpoint, row in share["consumers"].items())
        yield (f"  Shared memory {name} · {share['memory_bytes_per_s']:g} B/s for intakes summing to "
               f"{share['intake_sum_bytes_per_s']:g} B/s · {consumers}. {share['basis']}")
    if any("enabled_power_basis" in bridge for bridge in summary["crossings"]):
        yield f"  {power_basis(ASYNC_FIFO)} {pulp_fifo.SCOPE}"
    for bridge in summary["crossings"]:
        endpoints = " ↔ ".join(bridge["endpoints"])
        if traffic := bridge.get("traffic"):
            endpoints += f" ({traffic})"
        if bridge.get("destination"):
            endpoints += f" → {bridge['destination']}"
        area = f"{bridge['area_mm2']:g} mm²"
        if "enabled_power_basis" in bridge:
            cost = (f"{area} · {bridge['leakage_w']:g} W estimated leakage · "
                    f"{bridge['enabled_dynamic_w']:g} W estimated enabled dynamic")
            if "enabled_energy_j_per_rank" in bridge:
                cost += f" · {bridge['enabled_energy_j_per_rank']:g} J/rank charged"
        else:
            cost = (f"{bridge['energy_pj_per_word']:g} pJ/word · {area} · "
                    f"{bridge['leakage_w']:g} W leakage · {bridge['idle_clock_w']:g} W idle clock")
        yield (f"  Clock crossing {endpoints} · {bridge['word_bytes']} B per word × {bridge['parallel_words']} · "
               f"{bridge['bytes_per_s']:g} B/s · {bridge['service_s_per_word'] * _HZ:g} ns word service · "
               f"{cost}"
               f" · {bridge['instances']} installed × {bridge['directions_per_instance']} directions"
               + (f" on {bridge['host']}" if bridge["host"] else "")
               + (f" · async FIFO {bridge['fifo_depth']} deep, {bridge['fill_latency_s'] * _HZ:g} ns fill"
                  if bridge["style"] == ASYNC_FIFO else " · four-phase handshake")
               + f" · {bridge['source']}"
               + (" · extrapolated width" if bridge["width_extrapolated"] else ""))
        for line in format_fifo_estimate(bridge):
            yield f"    {line}"
        for endpoint, frequency in bridge["unqualified_endpoint_clocks"].items():
            yield f"    {endpoint} at {frequency:g} GHz is an unqualified protocol cadence."
    from noblewoods.derivations.clock_tree import format_distribution

    yield from format_distribution(summary)
