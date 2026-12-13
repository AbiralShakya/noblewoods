"""Input geometry and physical implementation of a hardware-managed tier."""
from dataclasses import asdict, dataclass
import math

from noblewoods.backends import openram
from noblewoods.spec import parse_bytes


@dataclass(frozen=True)
class CacheGeometry:
    line_bytes: int
    ways: int
    banks: int
    slices: int
    replacement: str
    write_policy: str
    write_allocate: bool
    inclusivity: str
    next_tier: str
    indexing: str = "modulo"
    allocation_gap_lines: int = 0
    port_schedule: str = "single_bank_bound"
    history_retention: str = "full"

    def sets(self, capacity):
        return int(capacity) // (self.line_bytes * self.ways)


def _table(data, path, required, optional=()):
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    for key in data:
        if not isinstance(key, str):
            raise ValueError(f"{path}: field name {key!r} must be a string")
    for field in sorted(required - data.keys()):
        raise ValueError(f"{path}.{field}: required")
    for field in sorted(data.keys() - required - set(optional)):
        raise ValueError(f"{path}.{field}: unknown field")
    return dict(data)


def _count(value, path):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path}: expected a positive integer")
    return value


def _quantity(value, path, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{path}: expected a finite {'positive' if positive else 'nonnegative'} number")
    return value


def geometry(data, capacity, path):
    optional = {"indexing", "allocation_gap_lines", "port_schedule", "history_retention"}
    data = _table(data, path, set(CacheGeometry.__dataclass_fields__) - optional, optional)
    line = data["line_bytes"]
    if type(line) is str:
        try:
            line = parse_bytes(line)
        except ValueError as exc:
            raise ValueError(f"{path}.line_bytes: {exc}") from exc
        if not math.isfinite(line) or not line.is_integer():
            raise ValueError(f"{path}.line_bytes: expected a whole byte count")
        line = int(line)
    data["line_bytes"] = _count(line, f"{path}.line_bytes")
    if line & (line - 1):
        raise ValueError(f"{path}.line_bytes: must be a power of two")
    for field in ("ways", "banks", "slices"):
        _count(data[field], f"{path}.{field}")
    for key, value in (("replacement", "lru"), ("write_policy", "write_back"),
                       ("inclusivity", "non_inclusive")):
        if data[key] != value:
            raise ValueError(f"{path}.{key}: supported policy is {value!r}")
    if data["write_allocate"] is not True:
        raise ValueError(f"{path}.write_allocate: must be true for write-back LRU")
    if type(data["next_tier"]) is not str or not data["next_tier"].strip():
        raise ValueError(f"{path}.next_tier: name the farther backing tier")
    if data.get("indexing", "modulo") not in ("modulo", "unknown"):
        raise ValueError(f"{path}.indexing: choose modulo or unknown")
    gap = data.get("allocation_gap_lines", 0)
    if type(gap) is not int or gap < 0:
        raise ValueError(f"{path}.allocation_gap_lines: expected a nonnegative integer")
    if data.get("port_schedule", "single_bank_bound") not in ("single_bank_bound", "balanced"):
        raise ValueError(f"{path}.port_schedule: choose single_bank_bound or balanced")
    if data.get("history_retention", "full") not in ("full", "capacity"):
        raise ValueError(f"{path}.history_retention: choose full or capacity")
    slots = line * data["ways"] * data["banks"] * data["slices"]
    if (type(capacity) not in (int, float) or not math.isfinite(capacity) or capacity <= 0
            or capacity % slots):
        raise ValueError(f"{path}.capacity: must hold whole sets in each bank and slice ({slots} B groups)")
    return CacheGeometry(**data)


def validate_tiers(hw):
    levels = {level.name: level for level in hw.memory}
    backing = set()
    for index, level in enumerate(hw.memory):
        if level.kind not in ("storage", "cache"):
            raise ValueError(f"hardware.memory.{level.name}.kind: choose storage or cache")
        if level.kind != "cache":
            if level.cache is not None or level.cache_array is not None:
                raise ValueError(f"hardware.memory.{level.name}.cache: requires kind: cache")
            continue
        path = f"hardware.memory.{level.name}"
        config = geometry(level.cache, level.capacity_bytes, f"{path}.cache")
        if config.next_tier not in [tier.name for tier in hw.memory[index + 1:]]:
            raise ValueError(f"{path}.cache.next_tier: must name a farther backing tier")
        far = levels[config.next_tier]
        if far.kind == "cache" or far.name in backing:
            raise ValueError(f"{path}.cache.next_tier: requires a unique software-managed backing tier")
        backing.add(far.name)
        if level.scope not in ("per_chip", "per_package"):
            raise ValueError(f"{path}.scope: declare a rank or package cache instance")
        placement_gap = hw.meta.get("fabric", {}).get("memory", {}).get(level.name, {}).get("sram_gap")
        if level.scope == "per_package":
            ranks = hw.meta.get("chips_per_package")
            if type(ranks) is not int or ranks < 1:
                raise ValueError(f"{path}.scope: package cache requires an integral meta.chips_per_package")
            if hw.system.chips % ranks:
                raise ValueError(f"{path}.scope: installed ranks must form whole packages")
            if ranks > 1 and (level.location not in ("package_25d", "stacked_3d") or not level.link):
                raise ValueError(f"{path}.link: multiple ranks need a routed path to the common package endpoint")
            if ranks > 1 and any(hw.link(name).bandwidth_bytes_per_s <= 0 for name in
                                 ((level.link,) if isinstance(level.link, str) else level.link)):
                raise ValueError(f"{path}.link: the shared endpoint needs positive installed wire capacity")
        elif level.location != "on_die" or (level.link and level.link != placement_gap):
            raise ValueError(f"{path}: rank cache requires an on-die SRAM endpoint or its compiled placement branch")
        if level.dram_timing:
            raise ValueError(f"{path}.dram_timing: tagged data and state require a cache controller")
        if level.staged_through or level.staging_buffer_bytes or level.holds:
            raise ValueError(f"{path}: hardware-managed capacity cannot be assigned to staging or operands")
        for other in hw.memory:
            if level.name in (other.staged_through or ()) or other.gather_reuse_level == level.name:
                raise ValueError(f"hardware.memory.{other.name}: {level.name!r} already intercepts its declared backing tier")
        if far.gather_reuse_level is not None:
            raise ValueError(f"hardware.memory.{far.name}: cache backing cannot also apply gather reuse")
        if level.access_granularity_bytes != config.line_bytes:
            raise ValueError(f"{path}.access_granularity_bytes: must equal cache.line_bytes")
        _quantity(level.bandwidth_bytes_per_s, f"{path}.bandwidth", positive=True)
        if level.cache_array is not None:
            if not isinstance(level.cache_array, dict):
                raise ValueError(f"{path}.cache_array: expected array characterization")
            for field in ("lookup_pj", "lookup_service_s"):
                _quantity(level.cache_array.get(field), f"{path}.cache_array.{field}", positive=True)
            if "address_bits" in level.cache_array:
                width = _count(level.cache_array["address_bits"], f"{path}.cache_array.address_bits")
                last_byte = math.ceil(far.capacity_bytes) - 1
                if last_byte.bit_length() > width:
                    raise ValueError(f"{path}.cache_array.address_bits: the backing tier exceeds the decoded address space")
        if hw.package.static_power_w is not None and level.leakage_w:
            raise ValueError(f"{path}.leakage_w: package static power already covers cache leakage")


def _macro(tech, words, width):
    limit = openram.max_words_per_bank(tech, width, "1rw")
    banks = 1
    while words // banks > limit and words % (banks * 2) == 0:
        banks *= 2
    characterized = min(words_per_macro for words_per_macro, bits in openram._grid(tech, "1rw")
                        if bits == width)
    # Unused rows in a minimum-depth macro consume area and leakage. They do
    # not add cache sets or change the index function.
    return openram.macro(tech, max(words, characterized * banks), width, banks, "1rw")


def characterize(config, capacity, raw, tech, path):
    """Compose per-way data macros and per-set tag and LRU state macros."""
    from noblewoods.fabric_routes import _controller_policy
    from silicon.links import _boundary_ff
    from silicon.tech import load_tech

    fields = {"clock_ghz", "address_bits", "data_word_bits", "tag_word_bits", "control"}
    raw = _table(raw, path, fields)
    control = _table(raw["control"], f"{path}.control",
                     {"area_mm2", "leakage_w", "energy_pj_per_request", "latency_ns", "source"})
    if not isinstance(control["source"], str) or not control["source"].strip():
        raise ValueError(f"{path}.control.source: required for the selector, tag compare, LRU and routing")
    ctrl = {key: _quantity(value, f"{path}.control.{key}", positive=True)
            for key, value in control.items() if key != "source"}
    g = config
    frequency = _quantity(raw["clock_ghz"], f"{path}.clock_ghz", positive=True)
    addr = _count(raw["address_bits"], f"{path}.address_bits")
    regions = g.banks * g.slices
    sets = g.sets(capacity)
    if sets & (sets - 1):
        raise ValueError(f"{path}: the characterized arrays require power-of-two set indexing")
    tag_bits = addr - (sets.bit_length() - 1) - (g.line_bytes.bit_length() - 1)
    if tag_bits < 1:
        raise ValueError(f"{path}.address_bits: address must include a tag above the set and line offset")
    data_width = _count(raw["data_word_bits"], f"{path}.data_word_bits")
    state_width = _count(raw["tag_word_bits"], f"{path}.tag_word_bits")
    if g.line_bytes * 8 % data_width:
        raise ValueError(f"{path}.data_word_bits: must divide a full data line")
    data_words = g.line_bytes * 8 // data_width
    # Each way has a tag plus valid/dirty bits and one exact LRU rank.
    state_bits = g.ways * (tag_bits + 2 + (g.ways - 1).bit_length())
    state_words = math.ceil(state_bits / state_width)
    try:
        data = _macro(tech, sets // regions, data_width)
        tags = _macro(tech, sets // regions, state_width)
    except (ValueError, LookupError, FileNotFoundError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if frequency > min(data["max_freq_ghz"], tags["max_freq_ghz"]):
        raise ValueError(f"{path}.clock_ghz: exceeds the characterized minimum array period")
    # Each bank serializes tag read, state update and line-array transactions.
    # Word stripes within a row share the selected way and operate in parallel.
    raw_rate = regions * g.line_bytes * frequency * 1e9
    n_data = regions * data_words * g.ways
    n_tags = regions * state_words
    # The fabric compiler admits the circuit node of its shared controller
    # policy; the OpenRAM node key names the same process in the array tables.
    node = load_tech(_controller_policy()["technology"])
    # A blocking bank keeps one incoming line and one victim. The registers
    # hold the complete line until the receiving port acknowledges it.
    buffer_bits = g.line_bytes * 8 + addr
    buffer_count = 2 * regions
    buffer_clock, buffer_toggle, buffer_leak, buffer_cell_area = _boundary_ff(
        node, node.vdd_nom, 1.0, buffer_bits)
    buffer_area = buffer_count * buffer_bits * buffer_cell_area * 1e-6
    buffer_idle = buffer_count * node.leak_power_uw(buffer_leak, node.vdd_nom) * 1e-6
    return {
        "capacity_bytes": capacity,
        "technology": "sram",
        "bandwidth_bytes_per_s": raw_rate,
        "shared_ceiling_bytes_per_s": raw_rate,
        "energy_pj_per_bit": data["read_pj_per_bit"],
        "write_energy_pj_per_bit": data["write_pj_per_bit"],
        "latency_ns": tags["clk_to_dout_ns"] + ctrl["latency_ns"] + data["clk_to_dout_ns"],
        "write_latency_ns": (2 / frequency) + ctrl["latency_ns"],
        "access_granularity_bytes": g.line_bytes,
        "area_mm2": n_data * data["area_mm2"] + n_tags * tags["area_mm2"] + buffer_area + ctrl["area_mm2"],
        "leakage_w": n_data * data["leakage_w"] + n_tags * tags["leakage_w"] + buffer_idle + ctrl["leakage_w"],
        "stream_efficiency": 1.0,
        "source": f"Data: {data['source']}. Tags and exact LRU state: {tags['source']}. Control: {control['source']}",
        "assumptions": {
            "cache_array.lookup_pj": f"Tag and state array energy includes this control input: {control['source']}",
            "cache_array.lookup_service_s": f"Serial tag service includes this control input: {control['source']}",
            "latency_ns": f"Serial tag and data latency includes this control input: {control['source']}",
            "write_latency_ns": f"Tag and data write latency includes this control input: {control['source']}",
            "area_mm2": f"Total array and control area includes this control input: {control['source']}",
            "leakage_w": f"Total idle leakage includes this control input: {control['source']}",
        },
        "cache_array": {
            "geometry": asdict(g), "data_macro": data, "tag_macro": tags, "tag_bits": tag_bits,
            "control": control,
            "address_bits": addr,
            "state_bits_per_set": state_bits, "data_macros": n_data, "tag_macros": n_tags,
            "line_buffers": {"count": buffer_count, "bits_each": buffer_bits, "area_mm2": buffer_area,
                             "leakage_w": buffer_idle, "energy_pj_per_capture": buffer_clock + buffer_toggle,
                             "capture_service_s": 1e-9 / frequency / regions,
                             "source": "Node-characterized boundary flip-flops at nominal voltage and full toggle."},
            "terminal_scan_pj_per_set": state_words * tags["read_energy_pj"] + ctrl["energy_pj_per_request"],
            "terminal_scan_service_s_per_set": (1 / frequency + ctrl["latency_ns"]) * 1e-9 / regions,
            "lookup_pj": state_words * (tags["read_energy_pj"] + tags["write_energy_pj"])
            + ctrl["energy_pj_per_request"],
            "lookup_service_s": (2 / frequency + ctrl["latency_ns"]) * 1e-9 / regions,
        },
    }
