"""Validate and compile named package network levels into physical link records."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from math import isclose, prod, sqrt

from noblewoods.backends.builtin import default_dims
from noblewoods.floorplan import integer, mapping, number


FIELD = "hardware.system.network_levels"
DECLARATION_FIELDS = ("network_levels", "collective_policy", "network_attachments", "network_endpoint",
                      "rank_order", "network_trace")
POLICIES = ("auto", "hierarchical", "flat", "flat_exchange")
COLLECTIVES = ("all_reduce", "reduce_scatter", "all_gather", "all_to_all", "p2p")
DIRECT = ("ring", "torus2d", "torus3d", "mesh2d", "fully_connected")
SWITCHED = ("switch", "fat_tree")
SPEED_OF_LIGHT_MM_PER_NS = 299.792458
WIRES_PER_EQUIVALENT_LANE = 1


@dataclass(frozen=True)
class Switch:
    radix: int
    forwarding_gbps: float
    latency_ns: float
    energy_pj_per_bit: float
    idle_w: float
    buffer_bytes: int
    source: str
    power_limit_w: float | None = None


@dataclass(frozen=True)
class NetworkLevel:
    name: str
    topology: str
    children: int
    stripes: int
    dims: tuple[int, ...]
    ports: int
    link: str
    switch: Switch | None = None
    leaf_children: int = field(default_factory=int)
    uplinks: int = field(default_factory=int)
    uplink: str | None = None
    spine: Switch | None = None
    payload_ratio: float = field(default_factory=lambda: float(True))
    uplink_payload_ratio: float = field(default_factory=lambda: float(True))

    @property
    def endpoints(self):
        return self.children * self.stripes

    @property
    def leaves(self):
        return self.children // self.leaf_children if self.uplink else 1

    @property
    def switches(self):
        return (self.leaves + self.uplinks) if self.uplink else int(self.switch is not None)


@dataclass(frozen=True)
class Endpoint:
    buffer_bytes: int
    io_gbps: float | None
    io_pj_per_bit: float | None
    add_gops: float | None
    add_pj: float | None
    reduction_format: str
    source: str
    buffer_tier: str
    # Fields left out of the declaration and derived at evaluation: the buffer SRAM's port rate and access
    # energy for transport, the installed vector unit's add rate and energy for reduction.
    derived: tuple[str, ...] = ()
    total_window_storage: tuple[float, float, float] | None = None

    def record(self):
        row = asdict(self)
        row.pop("total_window_storage")
        if not self.derived:
            del row["derived"]
        return row


def text(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: give nonempty text")
    return value


def policies(value):
    if not isinstance(value, dict):
        raise ValueError("hardware.system.collective_policy: give a mapping from collective to policy")
    for kind, policy in value.items():
        path = f"hardware.system.collective_policy.{kind}"
        if kind not in COLLECTIVES or policy not in POLICIES:
            raise ValueError(f"{path}: use {', '.join(POLICIES)} for {', '.join(COLLECTIVES)}")
        if kind in ("p2p", "all_to_all") and policy == "hierarchical":
            raise ValueError(f"{path}: use a flat policy or auto for {kind}")
        if kind == "p2p" and policy == "flat_exchange":
            raise ValueError(f"{path}: use flat or auto for {kind}")
    return value


def validate_levels(system):
    """Validate the hierarchy's shape and switching inventory before provisioning."""
    rows = system["network_levels"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{FIELD}: give a nonempty list ordered from the innermost to the outermost level")
    if any(system.get(name) is not None for name in ("within", "between")):
        raise ValueError(f"{FIELD}: give named levels or legacy system.within/system.between")
    packages = integer(system["packages"], "hardware.system.packages", positive=True)
    ranks = integer(system["chips_per_package"], "hardware.system.chips_per_package", positive=True)
    external_children = []
    levels = []
    names = set()
    for index, row in enumerate(rows):
        stripes = levels[-1].endpoints if levels else prod(())
        path = f"{FIELD}[{index}]"
        mapping(row, path, ("name", "group_size", "topology", "attachment", "host", "lanes", "lane_gbps",
                            "links_per_chip", "length_mm"), ("scope", "dimensions", "switch", "fat_tree", "source"))
        name = text(row["name"], f"{path}.name")
        if name in names or any(char in name for char in ".:/ "):
            raise ValueError(f"{path}.name: give a unique name without dots, colons, slashes or spaces")
        names.add(name)
        children = integer(row["group_size"], f"{path}.group_size", positive=True)
        if children < 2:
            raise ValueError(f"{path}.group_size: a level must connect at least two child groups")
        scope = row.get("scope", "external")
        expected = "package" if index == 0 and ranks > 1 else "external"
        if scope != expected:
            raise ValueError(f"{path}.scope: use {expected} for this level given chips_per_package={ranks}")
        if scope == "package" and children != ranks:
            raise ValueError(f"{path}.group_size: must equal chips_per_package ({ranks}) for intra-package wiring")
        topology = text(row["topology"], f"{path}.topology")
        if topology not in DIRECT + SWITCHED:
            raise ValueError(f"{path}.topology: expected one of {', '.join(DIRECT + SWITCHED)}")
        for field in ("attachment", "host"):
            text(row[field], f"{path}.{field}")
        if "source" in row:
            text(row["source"], f"{path}.source")
        integer(row["lanes"], f"{path}.lanes", positive=True)
        number(row["lane_gbps"], f"{path}.lane_gbps", positive=True)
        number(row["length_mm"], f"{path}.length_mm")
        ports = integer(row["links_per_chip"], f"{path}.links_per_chip", positive=True)
        dims = dimensions(row, topology, children, path)
        switch = switch_record(row, topology, path)
        link = f"fabric_{name}"
        level = NetworkLevel(name, topology, children, stripes, dims, ports, link, switch)
        if topology == "fat_tree":
            level = fat_tree(level, row, path)
        elif "fat_tree" in row:
            raise ValueError(f"{path}.fat_tree: only the fat_tree topology uses this record")
        required = (children - 1 if topology == "fully_connected" else
                    sum(min(2, side - 1) for side in dims) if topology in DIRECT else 1)
        if ports < required or (switch and ports != required):
            requirement = "exactly" if switch else "at least"
            raise ValueError(f"{path}.links_per_chip: {topology} requires {requirement} {required} ports per chip")
        if switch:
            leaf_ports = (level.leaf_children * stripes + level.uplinks) if level.uplink else level.endpoints
            if leaf_ports > switch.radix:
                raise ValueError(f"{path}.switch.radix: requires {leaf_ports} ports (including all chip stripes and uplinks)")
            if level.uplink and level.leaves > level.spine.radix:
                raise ValueError(f"{path}.fat_tree.spine.radix: requires {level.leaves} leaf ports")
        levels.append(level)
        if scope == "external":
            external_children.append(children)
    if prod(external_children) != packages:
        raise ValueError(f"{FIELD}: product of group_size values must equal hardware.system.packages ({packages})")
    policies(system.get("collective_policy", {}))
    return levels


def dimensions(row, topology, children, path):
    if "dimensions" not in row:
        return default_dims(children, topology)
    dims = row["dimensions"]
    if (topology not in ("torus2d", "torus3d", "mesh2d") or not isinstance(dims, list)
            or len(dims) != len(default_dims(children, topology)) or
            any(type(dim) is not int or dim < 1 for dim in dims) or prod(dims) != children):
        raise ValueError(f"{path}.dimensions: give topology dimension lengths with product group_size")
    return tuple(dims)


def switch_record(row, topology, path):
    field = f"{path}.switch"
    if topology not in SWITCHED:
        if "switch" in row:
            raise ValueError(f"{field}: give switch resources only for a switched topology")
        return None
    return parse_switch(row.get("switch"), field)


def parse_switch(value, field):
    record = mapping(value, field, ("radix", "forwarding_gbps", "latency_ns", "energy_pj_per_bit",
                                   "idle_w", "buffer_bytes", "source"), ("power_limit_w",))
    return Switch(integer(record["radix"], f"{field}.radix", positive=True),
                  number(record["forwarding_gbps"], f"{field}.forwarding_gbps", positive=True),
                  number(record["latency_ns"], f"{field}.latency_ns"),
                  number(record["energy_pj_per_bit"], f"{field}.energy_pj_per_bit"),
                  number(record["idle_w"], f"{field}.idle_w"),
                  integer(record["buffer_bytes"], f"{field}.buffer_bytes", positive=True),
                  text(record["source"], f"{field}.source"),
                  number(record["power_limit_w"], f"{field}.power_limit_w", positive=True)
                  if "power_limit_w" in record else None)


def fat_tree(level, row, path):
    field = f"{path}.fat_tree"
    tree = mapping(row.get("fat_tree"), field, ("leaf_group_size", "uplinks_per_leaf", "length_mm"),
                   ("attachment", "lanes", "lane_gbps", "spine"))
    leaf = integer(tree["leaf_group_size"], f"{field}.leaf_group_size", positive=True)
    if leaf >= level.children or level.children % leaf:
        raise ValueError(f"{field}.leaf_group_size: use a proper divisor of group_size")
    uplinks = integer(tree["uplinks_per_leaf"], f"{field}.uplinks_per_leaf", positive=True)
    number(tree["length_mm"], f"{field}.length_mm")
    spine = parse_switch(tree["spine"], f"{field}.spine") if "spine" in tree else level.switch
    return replace(level, leaf_children=leaf, uplinks=uplinks, uplink=f"{level.link}:uplink", spine=spine)


ATTACHMENTS = "hardware.system.network_attachments"


ENDPOINT_DERIVABLE = ("io_gbps", "io_pj_per_bit", "add_gops", "add_pj")


def endpoint_profile(system, assertions=None):
    """Rank-local transport and reduction. Omitted rates and energies derive from installed hardware:
    transport from the buffer SRAM alone, reduction from the vector unit's characterized add."""
    path = "hardware.system.network_endpoint"
    row = mapping(system.get("network_endpoint"), path, ("buffer_bytes", "reduction_format", "source", "buffer_tier"),
                  ENDPOINT_DERIVABLE)
    if assertions:
        row = assertions.overlay({"network_endpoint": row}, only={"network_endpoint"})["network_endpoint"]
    fmt = row["reduction_format"]
    if fmt not in ("fp32", "fp16", "bf16", "int32", "int8"):
        raise ValueError(f"{path}.reduction_format: use a byte-aligned, unscaled format")
    if ("add_gops" in row) != ("add_pj" in row):
        raise ValueError(f"{path}: give add_gops and add_pj together, or omit both to use the vector unit's add")
    declared = {key: number(row[key], f"{path}.{key}", positive=key.endswith("gops") or key == "io_gbps")
                for key in ENDPOINT_DERIVABLE if key in row}
    return Endpoint(integer(row["buffer_bytes"], f"{path}.buffer_bytes", positive=True),
                    declared.get("io_gbps"), declared.get("io_pj_per_bit"),
                    declared.get("add_gops"), declared.get("add_pj"), fmt, text(row["source"], f"{path}.source"),
                    text(row["buffer_tier"], f"{path}.buffer_tier"),
                    tuple(key for key in ENDPOINT_DERIVABLE if key not in row))


def vector_add(hw, fmt):
    """Installed element-add rate (Gop/s per rank) and energy (pJ per add) of the rank's vector unit."""
    from noblewoods.evaluate import HZ_PER_GHZ

    path = "hardware.system.network_endpoint.add_gops"
    typed = f"add:{fmt}"
    for unit in hw.compute:
        if unit.kind not in ("vector", "scalar") or (unit.executes and "vector" not in unit.executes):
            continue
        energy = unit.energy_pj_per_vector_op.get(typed)
        rate = unit.vector_ops_per_s.get(typed)
        if rate is None:
            per_cycle = unit.vector_rates.get(typed)
            if per_cycle and unit.freq_ghz:
                rate = per_cycle * unit.count * unit.freq_ghz * HZ_PER_GHZ
        if rate and energy is not None:
            return rate / HZ_PER_GHZ, energy, unit.name
    raise ValueError(f"{path}: no installed vector unit states an add rate and energy for {fmt}; declare add_gops and add_pj")


def endpoint_storage(hw, endpoint):
    from noblewoods.mappers.base import CapacityError, level_capacity

    tier = next((item for item in hw.memory if item.name == endpoint.buffer_tier), None)
    path = "hardware.system.network_endpoint"
    if tier is None or tier.location != "on_die" or tier.technology != "sram" or tier.scope == "per_unit":
        raise ValueError(f"{path}.buffer_tier: name shared on-die SRAM")
    if endpoint.buffer_bytes > level_capacity(hw, tier):
        raise CapacityError(f"{path}.buffer_bytes: exceeds {tier.name!r} capacity ({level_capacity(hw, tier):g} B)")
    return tier


def effective_endpoint(hw, endpoint):
    from noblewoods.evaluate import BITS_PER_BYTE, HZ_PER_GHZ

    if endpoint is None:
        return None
    tier = endpoint_storage(hw, endpoint)
    rates = (tier.bandwidth_bytes_per_s, tier.read_ceiling_bytes_per_s,
             tier.write_ceiling_bytes_per_s, tier.shared_ceiling_bytes_per_s)
    storage_rate = min(rate for rate in rates if rate is not None) * BITS_PER_BYTE / HZ_PER_GHZ
    read, write = tier.energy_pj_per_bit, tier.write_energy_pj_per_bit
    if read is None:
        raise ValueError("hardware.system.network_endpoint.buffer_tier: shared SRAM needs a read energy cost")
    # An omitted write coefficient inherits the SRAM read coefficient.
    storage_energy = max(read, read if write is None else write)
    io_gbps = storage_rate if endpoint.io_gbps is None else min(endpoint.io_gbps, storage_rate)
    io_pj = storage_energy + (endpoint.io_pj_per_bit or float())
    add_gops, add_pj = endpoint.add_gops, endpoint.add_pj
    if add_gops is None:
        add_gops, add_pj, _ = vector_add(hw, endpoint.reduction_format)
    table = hw.meta.get("thermal_component_characterization", {}).get(f"memory:{tier.name}", {})
    total_window_storage = None
    if "idle_power_basis" in table.get("stock_liberty", {}):
        if not tier.access_granularity_bytes or write is None:
            raise ValueError("hardware.system.network_endpoint.buffer_tier: total-window SRAM needs a word size and write energy")
        total_window_storage = (tier.access_granularity_bytes, read, write)
        io_pj = endpoint.io_pj_per_bit or float()
    return replace(endpoint, io_gbps=io_gbps, io_pj_per_bit=io_pj, add_gops=add_gops, add_pj=add_pj,
                   total_window_storage=total_window_storage)


def rank_order(system):
    if "rank_order" not in system:
        return ()
    count = system["packages"] * system["chips_per_package"]
    order = system["rank_order"]
    if (not isinstance(order, list) or len(order) != count or any(type(rank) is not int for rank in order)
            or set(order) != set(range(count))):
        raise ValueError(f"hardware.system.rank_order: give a permutation of the {count} installed chip indices")
    return tuple(order)


DERIVED_CHANNEL_FIELDS = ("reach_mm", "line_gbps_per_mm", "data_bits", "line_bits", "derive", "source")
DERIVED_CHANNEL_KINDS = ("interposer_25d",)


def derived_profile(row, path):
    """A channel whose driver, wire, receiver, delay and idle come from silicon.links at each level's route
    length and lane rate, instead of an endpoint envelope."""
    from silicon.links import validate_link_inputs

    mapping(row, path, DERIVED_CHANNEL_FIELDS, ("operating_mode", "kind"))
    derive = mapping(row["derive"], f"{path}.derive")
    kind = derive.get("kind", row.get("kind", "interposer_25d"))
    if kind not in DERIVED_CHANNEL_KINDS or row.get("kind", kind) != kind:
        raise ValueError(f"{path}.derive.kind: derived package channels support {', '.join(DERIVED_CHANNEL_KINDS)}")
    for key in ("length_mm", "clock_ghz"):
        if key in derive:
            raise ValueError(f"{path}.derive.{key}: each level's length_mm and lane_gbps set the derived channel")
    validate_link_inputs({**derive, "kind": kind}, f"{path}.derive", deferred=("length_mm",))
    number(row["reach_mm"], f"{path}.reach_mm", positive=True)
    if row["line_gbps_per_mm"] != "pdn":
        number(row["line_gbps_per_mm"], f"{path}.line_gbps_per_mm", positive=True)
    for key in ("data_bits", "line_bits"):
        integer(row[key], f"{path}.{key}", positive=True)
    if row["data_bits"] > row["line_bits"]:
        raise ValueError(f"{path}.line_bits: must be at least data_bits")
    text(row["source"], f"{path}.source")
    return {**row, "kind": kind, "derive": {**derive, "kind": kind}}


def derived_channel(profile, technology, lanes, lane_rate, length, path, attachment=None):
    """Characterize one directional link class of a derived channel and convert it to payload units."""
    from noblewoods.design_attachments import record_clock_boundary
    from noblewoods.fabric_path_timing import LOCAL_HANDOFF_STAGES, charge_local_link_estimates
    from silicon.links import characterize_link, validate_link_inputs

    params = {**profile["derive"], "length_mm": length, "clock_ghz": lane_rate}
    validate_link_inputs(params, f"{path}.derive")
    kind = params.pop("kind")
    try:
        model = asdict(characterize_link(f"{path}.channel", technology, kind, lanes=lanes,
                                         source=profile["source"], **params))
    except ValueError as error:
        raise ValueError(f"{path}: the derived {profile['kind']} channel does not close at {lane_rate:g} Gb/s over "
                         f"{length:g} mm ({error})") from None
    if model["lane_rate_gbps"] < lane_rate and not isclose(model["lane_rate_gbps"], lane_rate):
        raise ValueError(f"{path}: the derived {profile['kind']} channel does not close at {lane_rate:g} Gb/s over "
                         f"{length:g} mm; its delay allows {model['lane_rate_gbps']:.3g} Gb/s")
    ratio = profile["data_bits"] / profile["line_bits"]
    model.pop("name")
    for key in ("energy_pj_per_bit", "fixed_pj_per_bit", "switching_pj_per_toggle", "coupling_pj_per_toggle"):
        if model.get(key) is not None:
            model[key] /= ratio
    for key in ("request_latency_ns", "write_latency_ns"):
        if model.get(key) is None:
            model.pop(key, None)
    model.update(lane_rate_gbps=model["lane_rate_gbps"] * ratio, wires_per_bit=WIRES_PER_EQUIVALENT_LANE,
                 timing_unknown=("phy_clock_handoff",))
    model["assumptions"] = {**model.get("assumptions", {}),
                            "latency_ns": "Driver, interposer RDL and microbump delay from silicon.links over the "
                                          "level's route length; clock recovery and deskew are not included.",
                            "energy_pj_per_bit": "Derived per line bit at the level's lane rate, divided by the payload "
                                                 "share data_bits / line_bits."}
    record_clock_boundary(model, "phy_clock_handoff")
    # The receiving FIFO runs on the half-rate forwarded clock of the derived lane.
    charge_local_link_estimates(model, f"{ATTACHMENTS}.{attachment}" if attachment else path,
                                corner=None, clock_ghz=lane_rate / 2, stages=LOCAL_HANDOFF_STAGES)
    return model


def channel_edge_density(profile, technology, lane_rate, path):
    """Edge density at the raw lane rate. ``pdn`` derives it from the interposer bump field: each duplex lane
    uses one transmit and one receive signal."""
    from noblewoods.design_attachments import edge_signals_per_mm

    derived = profile["line_gbps_per_mm"] == "pdn"
    signals, detail = edge_signals_per_mm(technology, f"{path}.line_gbps_per_mm",
                                          bump_pitch_um=profile["derive"].get("bump_pitch_um"), reserve_power=derived)
    ceiling = signals / 2 * lane_rate
    if derived:
        return number(ceiling, f"{path}.line_gbps_per_mm", positive=True), detail
    density = profile["line_gbps_per_mm"]
    if density > ceiling and not isclose(density, ceiling):
        raise ValueError(f"{path}.line_gbps_per_mm: exceeds the {ceiling:g} Gb/s/mm geometric ceiling")
    return density, None


# Charged timing terms of a declared attachment, each priced from the profile's own numbers.
TIMING_TERMS = {"endpoint_latency_ns": "endpoint_timing", "flight_mm_per_ns": "channel_flight_timing"}
_EVIDENCE_FIELDS = {"default_assumption": ("source_class", "basis"), "published": ("source",),
                    "derived": ("source", "inputs")}
_SOURCE_CLASSES = ("standard_range", "local_characterization", "design_budget")
PHYSICAL_QUALIFICATION = ("not claimed: the evidence supports the charged endpoint and flight timing only; "
                          "signal integrity, equalization and protocol compliance are outside this model")


def timing_evidence(row, path):
    """Validate the scoped basis for a declared attachment's charged endpoint and flight timing."""
    field = f"{path}.timing_evidence"
    entry = row["timing_evidence"]
    if not isinstance(entry, dict):
        raise ValueError(f"{field}: expected a mapping")
    kind = entry.get("kind")
    if kind not in _EVIDENCE_FIELDS:
        raise ValueError(f"{field}.kind: choose {', '.join(_EVIDENCE_FIELDS)}")
    mapping(entry, field, ("kind", "covers", "scope", "max_line_gbps_per_lane", "max_reach_mm",
                           *_EVIDENCE_FIELDS[kind]))
    covers = entry["covers"]
    if (not isinstance(covers, list) or not covers or len(set(covers)) != len(covers)
            or not set(covers) <= TIMING_TERMS.keys()):
        raise ValueError(f"{field}.covers: list one or both of {', '.join(TIMING_TERMS)}")
    text(entry["scope"], f"{field}.scope")
    if kind == "default_assumption":
        if entry["source_class"] not in _SOURCE_CLASSES:
            raise ValueError(f"{field}.source_class: choose {', '.join(_SOURCE_CLASSES)}")
        text(entry["basis"], f"{field}.basis")
    else:
        text(entry["source"], f"{field}.source")
    if kind == "derived":
        inputs = entry["inputs"]
        if not isinstance(inputs, list) or not inputs:
            raise ValueError(f"{field}.inputs: list the calculation's inputs")
        for index, item in enumerate(inputs):
            text(item, f"{field}.inputs[{index}]")
    for key, envelope in (("max_line_gbps_per_lane", "line_gbps_per_lane"), ("max_reach_mm", "reach_mm")):
        bound = number(entry[key], f"{field}.{key}", positive=True)
        if bound > row[envelope]:
            raise ValueError(f"{field}.{key}: exceeds the attachment envelope {envelope} ({row[envelope]:g})")
    return entry


def channel_timing(profile, attachment, lane_rate, length, path):
    """Return the unresolved timing stages and the stated basis of one declared channel.

    The charged latency is the endpoint budget plus flight at the declared velocity. Evidence
    that covers a term resolves that term for routes inside the evidence's rate and reach scope;
    a route outside that scope is rejected. Physical channel qualification is never claimed."""
    entry = profile.get("timing_evidence")
    if entry is None:
        return ("physical_channel_closure",), None
    field = f"{ATTACHMENTS}.{attachment}.timing_evidence"
    if lane_rate > entry["max_line_gbps_per_lane"]:
        raise ValueError(f"{path}.lane_gbps: {lane_rate:g} Gb/s exceeds the {field} scope "
                         f"({entry['max_line_gbps_per_lane']:g} Gb/s)")
    if length > entry["max_reach_mm"]:
        raise ValueError(f"{path}.length_mm: {length:g} mm exceeds the {field} scope ({entry['max_reach_mm']:g} mm)")
    unresolved = tuple(stage for term, stage in TIMING_TERMS.items() if term not in entry["covers"])
    basis = {"attachment": attachment, **entry,
             "charged_terms": {"endpoint_latency_ns": profile["endpoint_latency_ns"],
                               "flight_ns": length / profile["flight_mm_per_ns"]},
             "unresolved": list(unresolved), "physical_qualification": PHYSICAL_QUALIFICATION}
    return unresolved, basis


def attachment_profiles(system):
    fields = ("reach_mm", "line_gbps_per_lane", "line_gbps_per_mm", "flight_mm_per_ns", "data_bits", "line_bits",
              "endpoint_latency_ns", "endpoint_pj_per_line_bit", "endpoint_idle_w_per_lane", "source")
    profiles = dict(mapping(system.get("network_attachments"), ATTACHMENTS))
    for name, row in profiles.items():
        path = f"{ATTACHMENTS}.{name}"
        text(name, ATTACHMENTS)
        if isinstance(row, dict) and "derive" in row:
            profiles[name] = derived_profile(row, path)
            continue
        mapping(row, path, fields, ("operating_mode", "kind", "timing_evidence"))
        if "timing_evidence" in row:
            timing_evidence(row, path)
        if "operating_mode" in row:
            text(row["operating_mode"], f"{path}.operating_mode")
        if row.get("kind", "offchip") not in ("offchip", "interposer_25d"):
            raise ValueError(f"{path}.kind: give offchip or interposer_25d")
        text(row["source"], f"{path}.source")
        for key in fields[:4]:
            number(row[key], f"{path}.{key}", positive=True)
        for key in fields[4:6]:
            integer(row[key], f"{path}.{key}", positive=True)
        for key in fields[6:9]:
            number(row[key], f"{path}.{key}")
        if row["data_bits"] > row["line_bits"]:
            raise ValueError(f"{path}.line_bits: must be at least data_bits")
        if row["flight_mm_per_ns"] > SPEED_OF_LIGHT_MM_PER_NS:
            raise ValueError(f"{path}.flight_mm_per_ns: must be at most the speed of light in vacuum")
    return profiles


def compile_levels(system, dies, used, *, normalized=None):
    """Reserve each installed chip-facing port in the regular package ledger."""
    from noblewoods.fabric import _reserve_edge_ports
    from noblewoods.presets.tile_derivations import DATA_ACTIVITY
    from noblewoods.process_nodes import process_node

    levels, profiles = normalized or (validate_levels(system), attachment_profiles(system))
    links, records = {}, {}
    compiled = []
    for level, row in zip(levels, system["network_levels"], strict=True):
        path = f"{FIELD}.{level.name}"
        profile = profiles.get(row["attachment"])
        if profile is None:
            raise ValueError(f"{path}.attachment: name a profile in {ATTACHMENTS}")
        host = row["host"]
        if host not in dies or dies[host]["role"] != "logic":
            raise ValueError(f"{path}.host: name a declared logic die")
        derived = "derive" in profile
        uses_derived = derived or ("fat_tree" in row and "derive" in profiles.get(
            row["fat_tree"].get("attachment", row["attachment"]), {}))
        # Declared-host networks carry no process node; only a derived channel needs one.
        technology = process_node(dies[host].get("node"), f"hardware.dies.{host}.node").require(
            "wiring_technology", f"hardware.dies.{host}.node") if uses_derived else None
        if not derived and row["lane_gbps"] > profile["line_gbps_per_lane"]:
            raise ValueError(f"{path}.lane_gbps: exceeds {row['attachment']} lane envelope "
                             f"({profile['line_gbps_per_lane']:g} Gb/s)")
        density, _ = (channel_edge_density(profile, technology, row["lane_gbps"], f"{ATTACHMENTS}.{row['attachment']}")
                           if derived else (profile["line_gbps_per_mm"], None))
        # The density is in raw line Gb/s per mm. Framing affects usable throughput only.
        try:
            edge = row["lanes"] * row["lane_gbps"] / density
        except OverflowError:
            edge = float("inf")
        edge = number(edge, f"{path} installed shoreline (mm)", positive=True)
        _reserve_edge_ports(used, host, edge, level.ports, f"{path}.links_per_chip")
        payload_ratio = profile["data_bits"] / profile["line_bits"]
        rows = {level.link: row}
        if level.uplink:
            rows[level.uplink] = {**row, **row["fat_tree"]}
        media = {}
        for key, connection in rows.items():
            field = f"{path}.fat_tree" if key == level.uplink else path
            attachment = text(connection["attachment"], f"{field}.attachment")
            profile = profiles.get(attachment)
            if profile is None:
                raise ValueError(f"{field}.attachment: name a profile in {ATTACHMENTS}")
            lane_rate = number(connection["lane_gbps"], f"{field}.lane_gbps", positive=True)
            lanes = integer(connection["lanes"], f"{field}.lanes", positive=True)
            if "derive" not in profile and lane_rate > profile["line_gbps_per_lane"]:
                raise ValueError(f"{field}.lane_gbps: exceeds {attachment} lane envelope")
            length = connection["length_mm"]
            if length > profile["reach_mm"]:
                raise ValueError(f"{field}.length_mm: {length:g} mm exceeds {attachment} reach ({profile['reach_mm']:g} mm)")
            kind = profile.get("kind", "offchip")
            if kind == "interposer_25d" and row.get("scope") != "package":
                raise ValueError(f"{field}.attachment: an interposer connects endpoints inside one package")
            ratio = profile["data_bits"] / profile["line_bits"]
            if "derive" in profile:
                links[key] = derived_channel(profile, technology, lanes, lane_rate, length, field, attachment)
            else:
                unresolved, timing_basis = channel_timing(profile, attachment, lane_rate, length, field)
                assumptions = {"*": "Channel closure depends on process, signal integrity and framing."}
                if timing_basis is not None:
                    stated = timing_basis.get("basis") or timing_basis["source"]
                    assumptions["latency_ns"] = (f"Endpoint and flight timing basis ({', '.join(timing_basis['covers'])}): "
                                                 f"{stated} Scope: {timing_basis['scope']} "
                                                 f"Physical channel qualification {PHYSICAL_QUALIFICATION}.")
                links[key] = {"kind": kind, "lanes": lanes, "wires_per_bit": WIRES_PER_EQUIVALENT_LANE,
                              "lane_rate_gbps": lane_rate * ratio,
                              "activity": DATA_ACTIVITY, "energy_pj_per_bit": profile["endpoint_pj_per_line_bit"] / ratio,
                              "leakage_w_per_lane": profile["endpoint_idle_w_per_lane"],
                              "latency_ns": profile["endpoint_latency_ns"] + length / profile["flight_mm_per_ns"],
                              "source": profile["source"], "timing_unknown": unresolved,
                              "assumptions": assumptions}
            media[key] = {"attachment": attachment, "operating_mode": profile.get("operating_mode"),
                          "length_mm": length, "max_reach_mm": profile["reach_mm"],
                          "line_rate_gbps_per_lane": lane_rate, "lanes_per_port": lanes,
                          "data_bits": profile["data_bits"], "line_bits": profile["line_bits"]}
            if "derive" not in profile:
                media[key]["timing_unknown"] = list(links[key]["timing_unknown"])
                if timing_basis is not None:
                    media[key]["timing_basis"] = timing_basis
            if "derive" in profile:
                own_density, own_escape = channel_edge_density(profile, technology, lane_rate, f"{ATTACHMENTS}.{attachment}")
                media[key].update(derived_channel=profile["derive"], line_gbps_per_mm=own_density,
                                  coupling_scope="baseline", timing_unknown=links[key]["timing_unknown"],
                                  **({"edge_escape": own_escape} if own_escape else {}))
        access = media[level.link]
        uplink = media.get(level.uplink)
        level = replace(level, payload_ratio=payload_ratio, uplink_payload_ratio=(
            uplink["data_bits"] / uplink["line_bits"] if uplink else float(True)))
        compiled.append(level)
        records[level.name] = {**asdict(level), "host": host, "attachment": row["attachment"],
                               "scope": row.get("scope", "external"),
                               **access, "uplink_channel": uplink,
                               "uplink_length_mm": uplink["length_mm"] if uplink else None,
                               "switches_per_group": level.switches,
                               "source": row.get("source", profiles[row["attachment"]]["source"]),
                               "channel_status": ("derived channel (silicon.links)" if derived
                                                  else "conditional envelope")}
    return links, compiled, records


def normalized_system(system, levels, endpoint, order):
    trace = system.get("network_trace", False)
    if type(trace) is not bool:
        raise ValueError("hardware.system.network_trace: give a boolean")
    return {"chips": levels[-1].endpoints, "collective_hierarchy": {
        "levels": levels, "policy": system.get("collective_policy", {}), "endpoint": endpoint, "rank_order": order,
        "trace": trace,
    }}


def explain_levels(hw, records):
    for row in records.values():
        for tag in ("link", "uplink"):
            if row[tag]:
                link = hw.links[row[tag]]
                row[f"{tag}_payload_bytes_per_s"] = link.bandwidth_bytes_per_s
                row[f"{tag}_latency_ns"] = link.latency_ns
                row[f"{tag}_energy_pj_per_payload_bit"] = link.energy_pj_per_bit


def compile_declared_network(raw, system, assertions=None):
    """Provision the same physical network when package geometry is declared as available edge."""
    from noblewoods.network_collectives import BACKEND, register

    network_fields = (*DECLARATION_FIELDS, "packages", "chips_per_package", "network_host")
    for field in ("packages", "chips_per_package", "network_host"):
        if field not in system:
            raise ValueError(f"hardware.system.{field}: required for a package network with declared host geometry")
    if "interconnect" in system or "collective_hierarchy" in system:
        raise ValueError(f"{FIELD}: remove the scalar interconnect or internal collective hierarchy")
    host_path = "hardware.system.network_host"
    host = mapping(system["network_host"], host_path, ("name", "available_edge_mm_per_side", "source"))
    name = text(host["name"], f"{host_path}.name")
    text(host["source"], f"{host_path}.source")
    side = number(host["available_edge_mm_per_side"], f"{host_path}.available_edge_mm_per_side", positive=True)
    area = number(raw.get("package", {}).get("area_mm2"), "hardware.package.area_mm2", positive=True)
    if side > sqrt(area):
        raise ValueError(f"{host_path}.available_edge_mm_per_side: exceeds the side length of the declared square die")
    ep = endpoint_profile(system, assertions)
    used = {name: {"edge_ports": []}}
    links, levels, records = compile_levels(system, {name: {"role": "logic"}}, used)
    order = rank_order(system)
    sides = defaultdict(float)
    for port in sorted(used[name]["edge_ports"], key=lambda port: -port["mm"]):
        face = min(range(4), key=lambda index: sides[index])
        sides[face] += port["mm"]
        if sides[face] > side:
            raise ValueError(f"{host_path}.available_edge_mm_per_side: {port['owner']} exceeds the shared available edge")
    configured = normalized_system(system, levels, ep, order)
    if "chips" in system and system["chips"] != configured["chips"]:
        raise ValueError("hardware.system.chips: must equal packages × chips_per_package")
    parsed = {key: value for key, value in system.items() if key not in network_fields}
    declared_links = mapping(raw.get("links", {}), "hardware.links")
    for name in links.keys() & declared_links.keys():
        raise ValueError(f"hardware.links.{name}: conflicts with the installed package network link")
    meta = {**raw.get("meta", {})}
    # An unresolved directional link coefficient uses a conservative whole
    # package endpoint attribution for a declared hardware record.
    meta.setdefault("thermal_attribution", {"link_die_fraction": float(True),
                                           "source": "Conservative attribution of package-side PHY energy to the die."})
    meta["package_network"] = {"network_levels": records, "network_endpoint": ep.record(),
                               "network_rank_order": order, "network_host": host}
    meta["backends"] = {**meta.get("backends", {}), "collective": BACKEND}
    register()
    return {**raw, "links": {**declared_links, **links}, "meta": meta}, {**parsed, **configured}
