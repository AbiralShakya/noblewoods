"""Declared command submission and device readiness on a fixed hardware schedule."""

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import ceil, isfinite

_NS = 1e-9
_GHZ = 1e9
# SI defining constant c = 299,792,458 m/s (BIPM SI Brochure, §2.2).
_LIGHT_MM_PER_NS = 299.792458
_STYLES = {"host_launched", "on_chip_sequencer", "static_schedule"}
_PCIE_SPEC = ("PCI Express Base Specification revisions 4.0 and 5.0, §§2.2.5–2.2.9, 2.6, 3.5, 4.2.2.3",
              "https://pcisig.com/specifications")


@lru_cache
def pcie_standard():
    from noblewoods.presets import HW_DIR
    from noblewoods.spec import load_yaml

    return load_yaml(HW_DIR.parent / "fabric" / "dispatch.yaml")["pcie"]


def _flit(generation):
    standard = pcie_standard()
    return standard["flit_mode"] if standard["generations"][generation].get("flit_mode") else None


def _signal_rate(generation):
    mode = pcie_standard()["generations"][generation]
    return mode["gt_per_s"] * mode["data_bits"] / mode["encoded_bits"]


def _lane_rate(generation):
    """Gb/s per lane and direction after line coding and, in Flit Mode, the flit's DLP, CRC and ECC bytes."""
    flit = _flit(generation)
    rate = _signal_rate(generation)
    return rate * flit["tlp_bytes"] / flit["flit_bytes"] if flit else rate


def _specification(generation):
    if flit := _flit(generation):
        return flit["specification"]
    document, url = _PCIE_SPEC
    return {"document": document, "url": url}


def _flit_operating_point(generation, lanes, flit):
    mode = pcie_standard()["generations"][generation]
    gt_per_s = mode["gt_per_s"]
    installed = _signal_rate(generation) * _GHZ * lanes / 8
    return {
        "gt_per_s_per_lane": gt_per_s,
        "gbaud_per_lane": gt_per_s / mode["bits_per_symbol"],
        "modulation": mode["modulation"],
        "installed_bytes_per_s_per_direction": installed,
        "tlp_region_bytes_per_s_per_direction": installed * flit["tlp_bytes"] / flit["flit_bytes"],
        "flit_serialization_s": flit["flit_bytes"] / installed,
        "flit_bytes": {name: flit[f"{name}_bytes"] for name in ("tlp", "dlp", "crc", "ecc")},
        "signaling_plane": "Serial lanes between link transmit and receive channel reference planes",
        "tlp_capacity_scope": "TLP bytes including headers per occupied transmitter FLIT wire time",
        "service_scope": ("Error-free L0 burst between Ordered Sets with flow-control credits available "
                          "and isolated FLITs per transaction group"),
        "actual_latency": "Requires implementation evidence for endpoint, channel, FLIT scheduling and completer",
    }


def _record(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a mapping")
    for key in sorted(set(required) - value.keys()):
        raise ValueError(f"{path}.{key}: required")
    for key in sorted(value.keys() - set(required) - set(optional), key=str):
        raise ValueError(f"{path}.{key}: unrecognized field")
    return value


def _number(row, key, path, *, zero=False, integer=False):
    value = row[key]
    try:
        valid = (type(value) in ((int,) if integer else (int, float)) and isfinite(value)
                 and (value >= 0 if zero else value > 0))
    except OverflowError:
        valid = False
    if not valid:
        kind = "integer" if integer else "number"
        raise ValueError(f"{path}.{key}: expected a {'non-negative' if zero else 'positive'} finite {kind}")
    return value


def _source(row, path):
    if not isinstance(row["source"], str) or not row["source"].strip():
        raise ValueError(f"{path}.source: describe the design declaration or cite the source and section")
    return row["source"]


def _scaled(row, key, path, scale, *, zero=False, reciprocal=False):
    value = _number(row, key, path, zero=zero)
    scaled = value * scale
    if not isfinite(scaled) or (value and (not scaled or reciprocal and not isfinite(1 / scaled))):
        raise ValueError(f"{path}.{key}: converted quantity must be finite and representable")
    return scaled


def _declared_source(row, path, *, cpu=False):
    field = f"{path}.source"
    source = _record(row["source"], field, ("classification", "basis"), ("reference", "sensitivity_fraction"))
    kind = source["classification"]
    allowed = ("standard", "characterization", "default_assumption")
    if not cpu:
        allowed = (*allowed, "declaration")
    if kind not in allowed:
        raise ValueError(f"{field}.classification: choose {', '.join(allowed)}; characterization must be for the modeled design")
    for key in ("basis", "reference"):
        if (key in source or key == "basis" or kind == "standard") and (
                not isinstance(source.get(key), str) or not source[key].strip() or "\n" in source[key]):
            raise ValueError(f"{field}.{key}: state the source and its applicable scope")
    if kind == "default_assumption":
        if not cpu:
            raise ValueError(f"{field}.classification: default-assumption sensitivity is supported for host_cpu")
        _record(source, field, ("sensitivity_fraction",), source)
        fraction = _number(source, "sensitivity_fraction", field)
        if fraction >= 1:
            raise ValueError(f"{field}.sensitivity_fraction: use a fraction between 0 and 1")
    elif "sensitivity_fraction" in source:
        raise ValueError(f"{field}.sensitivity_fraction: only default assumptions use this parameter")
    return dict(source)


@dataclass(frozen=True)
class Sequencer:
    clock_ghz: float
    issue_cycles: int
    interval_cycles: int
    slots: int
    source: dict
    issue_s: float | None = None
    initiation_s: float | None = None

    @property
    def latency_s(self):
        return self.issue_cycles / (self.clock_ghz * _GHZ) if self.issue_s is None else self.issue_s

    @property
    def interval_s(self):
        return self.interval_cycles / (self.clock_ghz * _GHZ) if self.initiation_s is None else self.initiation_s


@dataclass(frozen=True)
class HostProtocol:
    cpu_s: float
    doorbell_s: float
    request_packets_s: tuple
    response_packets_s: tuple
    completion_s: float
    propagation_s: float
    dma_slots: int
    completion_visibility_s: float
    prerecord_s: float
    graph: bool
    cpu_instructions: int
    cpu_accesses: int
    host_sources: dict
    build_s: float
    publication_s: float
    descriptor_requests: int
    minimum_flight_s: float
    issue_flit_bytes: tuple[int, int] | None


@dataclass(frozen=True)
class Control:
    style: str
    sequencer: Sequencer | None = None
    host: HostProtocol | None = None
    waits: tuple = ()
    missing: tuple = ()
    load: HostProtocol | None = None
    load_amortization: int = field(default_factory=int)
    interface: dict | None = None
    path: str = "options.control"
    asserted: dict = field(default_factory=dict)
    schedule_load_s: float | None = None
    derived_control: "Control | None" = None


def _sequencer(value, path):
    keys = ("clock_ghz", "issue_cycles", "initiation_cycles", "queue_entries", "source")
    row = _record(value, path, keys)
    clock = _scaled(row, "clock_ghz", path, _GHZ, reciprocal=True)
    issue, interval, slots = (_number(row, key, path, integer=True) for key in keys[1:4])
    for key, cycles in zip(keys[1:3], (issue, interval)):
        if not isfinite(cycles / clock):
            raise ValueError(f"{path}.{key}: duration at the declared clock must be finite")
    return Sequencer(row["clock_ghz"], issue, interval, slots, _declared_source(row, path))


def _host(value, path):
    standard = pcie_standard()
    keys = ("protocol", "host_cpu", "pcie")
    row = _record(value, path, keys)
    ppath, cpath, lpath = (f"{path}.{key}" for key in keys)
    pkeys = ("descriptor_bytes", "argument_bytes", "doorbell_writes", "doorbell_bytes",
             "completion_bytes", "pre_recorded", "submission_fence_instructions", "source")
    proto = _record(row["protocol"], ppath, pkeys)
    sizes = {key: _number(proto, key, ppath, integer=True, zero=key in
                         {"argument_bytes", "completion_bytes", "submission_fence_instructions"})
             for key in pkeys if key not in {"source", "pre_recorded"}}
    graph = proto["pre_recorded"]
    if type(graph) is not bool:
        raise ValueError(f"{ppath}.pre_recorded: expected true or false")
    for key in ("descriptor_bytes", "argument_bytes", "doorbell_bytes", "completion_bytes"):
        if sizes[key] % standard["doubleword_bytes"]:
            raise ValueError(f"{ppath}.{key}: use whole PCIe doublewords")
    ckeys = ("clock_ghz", "issue_width", "word_bytes", "cache_line_bytes", "cache_latency_cycles",
             "dram_latency_ns", "buffer_residency", "source")
    cpu = _record(row["host_cpu"], cpath, ckeys)
    cpu_source = _declared_source(cpu, cpath, cpu=True)
    clock = _scaled(cpu, "clock_ghz", cpath, _GHZ, reciprocal=True)
    width, word, line, cache = (_number(cpu, key, cpath, integer=True) for key in ckeys[1:5])
    if line % word:
        raise ValueError(f"{cpath}.cache_line_bytes: must be a multiple of word_bytes")
    dram = _scaled(cpu, "dram_latency_ns", cpath, _NS)
    residency = cpu["buffer_residency"]
    if residency not in ("cache", "dram"):
        raise ValueError(f"{cpath}.buffer_residency: choose cache or dram")
    cache_s = cache / clock
    if not isfinite(cache_s):
        raise ValueError(f"{cpath}.cache_latency_cycles: duration at the declared clock must be finite")
    access_s = cache_s if residency == "cache" else dram
    # Copy each aligned buffer with a load and store per machine word.
    # Line reads and write ownership are serial, with one access per line
    # on each side. The publication fence precedes the doorbell stores.
    word_accesses = sum(ceil(sizes[key] / word) for key in ("descriptor_bytes", "argument_bytes"))
    line_accesses = sum(ceil(sizes[key] / line) for key in ("descriptor_bytes", "argument_bytes"))
    fence = sizes["submission_fence_instructions"]
    doors = sizes["doorbell_writes"]
    build = ceil(2 * word_accesses / width) / clock + 2 * line_accesses * access_s
    publish = (fence + ceil(doors / width)) / clock

    lkeys = ("generation", "lanes", "length_mm", "propagation_mm_per_ns", "endpoint_delay_ns",
             "max_payload_bytes", "max_read_request_bytes", "outstanding_reads", "source")
    link = _record(row["pcie"], lpath, lkeys)
    generation, lanes = (_number(link, key, lpath, integer=True) for key in lkeys[:2])
    if generation not in standard["generations"]:
        supported = ", ".join(str(key) for key in sorted(standard["generations"]))
        raise ValueError(f"{lpath}.generation: choose a PCIe generation from {supported}")
    flit = _flit(generation)
    widths = (flit or standard)["lane_counts"]
    if lanes not in widths:
        raise ValueError(f"{lpath}.lanes: state a PCIe link width for generation {generation}: "
                         f"{', '.join(map(str, widths))}")
    operating_point = _flit_operating_point(generation, lanes, flit) if flit else None
    byte_rate = (operating_point["tlp_region_bytes_per_s_per_direction"] if operating_point
                 else _lane_rate(generation) * _GHZ * lanes / 8)
    length, velocity, endpoint = (_number(link, key, lpath, zero=key != "propagation_mm_per_ns")
                                  for key in lkeys[2:5])
    if velocity > _LIGHT_MM_PER_NS:
        raise ValueError(f"{lpath}.propagation_mm_per_ns: must not exceed {_LIGHT_MM_PER_NS} mm/ns (vacuum light speed)")
    flight_ns = length / velocity
    if not isfinite(flight_ns):
        raise ValueError(f"{lpath}.propagation_mm_per_ns: route propagation time must be finite")
    mps, mrrs, slots = (_number(link, key, lpath, integer=True) for key in lkeys[5:8])
    for key, size in zip(lkeys[5:7], (mps, mrrs)):
        if size not in standard["payload_sizes_bytes"]:
            raise ValueError(f"{lpath}.{key}: expected a PCIe power of two from 128 to 4096 bytes")
    for key in ("doorbell_bytes", "completion_bytes"):
        if sizes[key] > mps:
            raise ValueError(f"{ppath}.{key}: write must fit max_payload_bytes")
    if flit:
        # A Flit Mode TLP has no framing token or LCRC of its own. The flit's
        # CRC covers all of its TLP bytes, so a receiver checks a TLP with its
        # whole flit: an isolated packet occupies whole flits at the signaling rate.
        framing = flit["tlp_framing_bytes"]
        wire_unit_s = operating_point["flit_serialization_s"]

        def wire_units(size):
            return ceil(size / flit["tlp_bytes"])

        def wire_time(units):
            return units * wire_unit_s
    else:
        framing = standard["framing_and_crc_bytes"]

        def wire_units(size):
            return size

        def wire_time(units):
            return units / byte_rate

    request_header = standard["request_header_bytes"] + framing
    request = wire_units(request_header)
    completion_header = standard["completion_header_bytes"] + framing
    responses = []
    # Naturally aligned spans start at a 4 KiB boundary. Split requests at
    # MRRS and completions at MPS, preserving request/response ownership.
    for key in ("descriptor_bytes", "argument_bytes"):
        size = sizes[key]
        for start in range(0, size, mrrs):
            payload = min(mrrs, size - start)
            packets = ceil(payload / mps)
            responses.append(wire_units(payload + packets * completion_header))
    doorbell = wire_units(request_header + sizes["doorbell_bytes"])
    completion = wire_units(request_header + sizes["completion_bytes"]) if sizes["completion_bytes"] else 0
    issue_flit_bytes = (
        (doors * doorbell + sum(responses)) * flit["flit_bytes"],
        len(responses) * request * flit["flit_bytes"],
    ) if flit else None
    flight = flight_ns * _NS
    endpoint_s = endpoint * _NS
    if not isfinite(build + publish):
        raise ValueError(f"{cpath}.clock_ghz: CPU submission duration must be finite at the declared clock")
    return HostProtocol(
        publish + (0.0 if graph else build), doors * wire_time(doorbell),
        (wire_time(request),) * len(responses), tuple(map(wire_time, responses)), wire_time(completion),
        flight + endpoint_s, slots, access_s, build if graph else 0.0, graph,
        (0 if graph else 2 * word_accesses) + fence + doors, 0 if graph else 2 * line_accesses,
        {"protocol": _declared_source(proto, ppath), "host_cpu": cpu_source, "pcie": _declared_source(link, lpath),
         "specification": _specification(generation),
         "generation": generation, "lanes": lanes,
         **({"flit_operating_point": operating_point} if operating_point else
            {"effective_bytes_per_s_per_direction": byte_rate}),
         "propagation_s_per_direction": flight, "endpoint_s_per_direction": endpoint_s},
        build, publish, ceil(sizes["descriptor_bytes"] / mrrs), length / _LIGHT_MM_PER_NS * _NS,
        issue_flit_bytes,
    )


def resolve_control(value, hw, launch_mode, *, path="options.control", use_assertions=True):
    attachment = hw.meta.get("host_interface")
    if value is None:
        pending = {field for field in hw.meta.get("asserted_inputs", {})
                   if field.startswith("dispatch.") and field != "dispatch.host_submit_time"}
        if use_assertions and pending:
            raise ValueError(f"asserted.{min(pending)}: requires an explicit dispatch declaration")
        if attachment:
            generation = attachment["generation"]
            bytes_per_lane = _lane_rate(generation) * _GHZ / 8
            lanes = attachment.get("lanes")
            interface = {**attachment, "effective_bytes_per_s_per_lane": bytes_per_lane,
                         "effective_bytes_per_s_per_direction": bytes_per_lane * lanes if lanes else None,
                         "specification": _specification(generation)}
            return Control("host_launched", missing=(f"{path}.host.protocol", f"{path}.host.host_cpu",
                           f"{path}.host.pcie.endpoint_delay_ns", f"{path}.sequencer",
                           *(() if lanes else (f"{path}.host.pcie.lanes",))), interface=interface)
        return Control("static_schedule")
    row = _record(value, path, ("style",), ("sequencer", "host", "host_wait_after",
                                          "schedule_load", "calls_per_schedule_load"))
    style = row["style"]
    if not isinstance(style, str) or style not in _STYLES:
        raise ValueError(f"{path}.style: choose {', '.join(sorted(_STYLES))}")
    fields = {"static_schedule": {"schedule_load", "calls_per_schedule_load"},
              "on_chip_sequencer": {"sequencer"},
              "host_launched": {"sequencer", "host", "host_wait_after"}}[style]
    _record(row, path, ("style",), fields)
    waits = row.get("host_wait_after", [])
    if (not isinstance(waits, list) or any(type(i) is not int or i <= 0 for i in waits)
            or sorted(set(waits)) != waits):
        raise ValueError(f"{path}.host_wait_after: list increasing positive command indices")
    seq = host = load = None
    amortization = 0
    if style != "static_schedule":
        seq = _sequencer(_record(row, path, ("sequencer",), row)["sequencer"], f"{path}.sequencer")
    if style == "host_launched":
        host = _host(_record(row, path, ("host",), row)["host"], f"{path}.host")
        if waits and not host.completion_s:
            raise ValueError(f"{path}.host.protocol.completion_bytes: a host wait needs completion signalling")
        if launch_mode == "graph" and not host.graph:
            raise ValueError(f"{path}.host.protocol.pre_recorded: graph launch_mode requires true")
    if "schedule_load" in row or "calls_per_schedule_load" in row:
        _record(row, path, ("schedule_load", "calls_per_schedule_load"), row)
        load = _host(row["schedule_load"], f"{path}.schedule_load")
        amortization = _number(row, "calls_per_schedule_load", path, integer=True)
    control = Control(style, seq, host, tuple(waits), load=load, load_amortization=amortization, path=path)
    return _assert_control(hw, control) if use_assertions else control


def _assert_control(hw, control):
    """Use the same scoped receipts that compile the physical rate declarations."""
    entries = {path: receipt for path, receipt in hw.meta.get("asserted_inputs", {}).items()
               if path.startswith("dispatch.")}
    if not entries:
        return control
    derived_control = control
    applied = {}

    def value(name, derived, *, minimum=float()):
        path = f"dispatch.{name}"
        if path not in entries:
            return derived
        entry = entries[path]
        stated = entry["value"]
        if stated < minimum:
            raise ValueError(f"asserted.{path}.value: minimum is {minimum:g} at the declared physical boundary")
        applied[path] = {**entry, "derived_value": derived}
        return stated

    seq = control.sequencer
    if seq is not None:
        clock = value("sequencer.clock_ghz", seq.clock_ghz)
        if not isfinite(clock * _GHZ) or not clock * _GHZ:
            raise ValueError("asserted.dispatch.sequencer.clock_ghz.value: expected a finite clock in Hz")
        seq = replace(seq, clock_ghz=clock, slots=value("sequencer.queue_entries", seq.slots))
        seq = replace(seq, issue_s=value("sequencer.issue_latency", seq.latency_s),
                      initiation_s=value("sequencer.initiation_interval", seq.interval_s))
    host = control.host or control.load
    if host is not None:
        sources = dict(host.host_sources)
        build = value("host_descriptor_build_time", host.build_s)
        publish = value("host_publication_time", host.publication_s)
        submit = value("host_submit_time", publish + (0 if host.graph else build))
        visibility = value("host_completion_visibility", host.completion_visibility_s)
        prerecord = value("host_prerecord_time", build if host.graph else host.prerecord_s)
        flight = value("route_delay", sources["propagation_s_per_direction"], minimum=host.minimum_flight_s)
        phy = value("one_way_phy_latency", sources["endpoint_s_per_direction"])
        doors = value("doorbell_service", host.doorbell_s, minimum=host.doorbell_s)
        completion = value("completion_return_service", host.completion_s, minimum=host.completion_s)
        requests = host.request_packets_s
        responses = list(host.response_packets_s)
        cut = host.descriptor_requests
        for name, start, end in (("command_read_service", 0, cut), ("argument_read_service", cut, len(requests))):
            physical = sum(requests[start:end]) + sum(responses[start:end])
            elapsed = value(name, physical, minimum=physical)
            if elapsed != physical:
                if start == end:
                    raise ValueError(f"asserted.dispatch.{name}.value: the protocol declares no such reads")
                # The request keeps its own wire time. Apply the service at
                # the completion of the corresponding response group.
                responses[end - 1] += elapsed - physical
        if completion and not host.completion_s:
            raise ValueError("asserted.dispatch.completion_return_service.value: completion signalling is disabled")
        sources.update(propagation_s_per_direction=flight, endpoint_s_per_direction=phy)
        host = replace(host, cpu_s=submit, doorbell_s=doors, response_packets_s=tuple(responses),
                       completion_s=completion, propagation_s=flight + phy, completion_visibility_s=visibility,
                       prerecord_s=prerecord, build_s=build, publication_s=publish, host_sources=sources)
        if control.load:
            control = replace(control, load=host)
        else:
            control = replace(control, host=host)
    load_s = None
    if control.load and "dispatch.schedule_load_time" in entries:
        baseline = Submission()
        release = baseline.submit(control.load, 0.0)
        derived = baseline.signal(control.load, release) + control.load.prerecord_s
        load_s = value("schedule_load_time", derived, minimum=derived)
    if missing := entries.keys() - applied.keys():
        raise ValueError(f"asserted.{min(missing)}: requires the corresponding dispatch declaration")
    return replace(control, sequencer=seq, asserted=applied, schedule_load_s=load_s, derived_control=derived_control)


@dataclass
class Channel:
    intervals: list = field(default_factory=list)

    def send(self, ready, seconds):
        if not seconds:
            return ready
        index = bisect_right(self.intervals, (ready, float("inf")))
        if index:
            ready = max(ready, self.intervals[index - 1][1])
        while index < len(self.intervals) and ready + seconds > self.intervals[index][0]:
            ready = max(ready, self.intervals[index][1])
            index += 1
        end = ready + seconds
        self.intervals.insert(index, (ready, end))
        return end


@dataclass
class Submission:
    downstream: Channel = field(default_factory=Channel)
    upstream: Channel = field(default_factory=Channel)
    dma_free: list = field(default_factory=list)
    cpu_free: float = field(default_factory=float)
    cpu_busy: float = field(default_factory=float)
    dma_round_trips: int = field(default_factory=int)
    first_stages: dict = field(default_factory=dict)

    def submit(self, host, release):
        cpu = host.cpu_s
        self.cpu_busy += cpu
        self.cpu_free = max(release, self.cpu_free) + cpu
        posted = self.downstream.send(self.cpu_free, host.doorbell_s) + host.propagation_s
        ready = posted
        for request, response in zip(host.request_packets_s, host.response_packets_s, strict=True):
            slot = min(range(len(self.dma_free)), key=self.dma_free.__getitem__, default=None)
            if len(self.dma_free) < host.dma_slots and (slot is None or self.dma_free[slot] > posted):
                slot = len(self.dma_free)
                self.dma_free.append(0.0)
            sent = self.upstream.send(max(posted, self.dma_free[slot]), request)
            host_ready = sent + host.propagation_s + host.completion_visibility_s
            done = self.downstream.send(host_ready, response) + host.propagation_s
            self.dma_free[slot] = done
            self.dma_round_trips += 1
            ready = max(ready, done)
        if not self.first_stages:
            self.first_stages.update(host_submission_s=cpu, posted_doorbells_s=posted - self.cpu_free,
                                     descriptor_and_arguments_dma_s=ready - posted)
        return ready

    def signal(self, host, release):
        if not host.completion_s:
            return release
        return self.upstream.send(release, host.completion_s) + host.propagation_s + host.completion_visibility_s


class ReadyCommands:
    """A finite command window feeding the existing device resource scheduler."""

    def __init__(self, control, count):
        self.control = control
        self.count = count
        self.submission = Submission()
        self.started = []
        self.frontend_free = self.host_release = self.final_signal = 0.0
        self.chain_first = []
        self.graph_ready = None
        self.launches = self.signals = self.next_index = 0

    def ready(self, index):
        cfg = self.control
        seq, host = cfg.sequencer, cfg.host
        release = self.host_release
        if index >= seq.slots:
            release = max(release, self.started[index - seq.slots])
        if host and not (host.graph and self.graph_ready is not None):
            ready = self.submission.submit(host, release)
            if host.graph:
                self.graph_ready = ready
            self.launches += 1
        else:
            ready = max(release, self.graph_ready or 0.0)
        issue = max(ready, self.frontend_free)
        self.frontend_free = issue + seq.interval_s
        ready = issue + seq.latency_s
        if index == 0 or index in cfg.waits:
            self.chain_first.append(ready - self.host_release)
        return ready

    def finished(self, index, start, finish, all_finished):
        self.started.append(start)
        host = self.control.host
        if host and (index + 1 in self.control.waits or index + 1 == self.count):
            self.final_signal = self.submission.signal(host, all_finished)
            self.signals += bool(host.completion_s)
            if index + 1 in self.control.waits:
                self.host_release = self.final_signal
                self.graph_ready = None


def dispatch_term(hw, kernels, durations, baseline, schedule, resource_times, comm_overlap, control,
                  *, enabled, bubble, visibility=None):
    result = _dispatch_term(hw, kernels, durations, baseline, schedule, resource_times, comm_overlap,
                            control, enabled=enabled, bubble=bubble, visibility=visibility)
    if control.asserted:
        result["asserted"] = {path: dict(receipt) for path, receipt in control.asserted.items()}
        if result["status"] == "charged":
            for path, receipt in result["asserted"].items():
                inputs = dict(hw.meta["asserted_inputs"])
                inputs.pop(path)
                alternative = _assert_control(replace(hw, meta={**hw.meta, "asserted_inputs": inputs}),
                                              control.derived_control)
                reference = _dispatch_term(hw, kernels, durations, baseline, schedule, resource_times, comm_overlap,
                                           alternative, enabled=enabled, bubble=bubble, visibility=visibility)
                receipt["controlled_sensitivity"] = {
                    metric: result[metric] - reference[metric]
                    for metric in ("first_ready_s", "host_busy_s", "exposed_s", "controlled_elapsed_s")
                }
    protocol = control.host or control.load
    if result["status"] != "charged" or protocol is None:
        return result
    source = protocol.host_sources["host_cpu"]
    if source["classification"] != "default_assumption":
        return result
    fraction = source["sensitivity_fraction"]
    points = []
    for multiplier in (1 - fraction, 1 + fraction):
        def vary(name, seconds):
            return seconds if f"dispatch.{name}" in control.asserted else seconds * multiplier

        perturbed = replace(protocol, cpu_s=vary("host_submit_time", protocol.cpu_s),
                            completion_visibility_s=vary("host_completion_visibility", protocol.completion_visibility_s),
                            prerecord_s=vary("host_prerecord_time", protocol.prerecord_s))
        variant = replace(control, **{"host" if control.host else "load": perturbed})
        changed = _dispatch_term(hw, kernels, durations, baseline, schedule, resource_times, comm_overlap,
                                 variant, enabled=enabled, bubble=bubble, visibility=visibility)
        points.append({"cpu_time_multiplier": multiplier, "exposed_s": changed["exposed_s"],
                       "controlled_elapsed_s": changed["controlled_elapsed_s"], "hardware_throughput_change": float()})
    field = "host" if control.host else "schedule_load"
    result["default_assumption"] = {"field": f"{control.path}.{field}.host_cpu", "basis": source["basis"],
                                    "sensitivity": points}
    return result


def _dispatch_term(hw, kernels, durations, baseline, schedule, resource_times, comm_overlap, control,
                   *, enabled, bubble, visibility):
    count = sum(seconds > 0 for seconds in durations)
    if control.waits and control.waits[-1] > count:
        raise ValueError(f"{control.path}.host_wait_after: command index exceeds realized kernel count")
    if not enabled:
        return {"status": "disabled", "style": control.style, "missing": []}
    if not count:
        return {"status": "inapplicable", "style": control.style, "event_count": int(), "missing": []}
    if control.missing:
        return {"status": "incomplete", "style": control.style, "event_count": None,
                "interface": control.interface, "missing": list(control.missing)}
    load_s = 0.0
    busy_s = 0.0
    if control.load:
        submit = Submission()
        loaded = submit.submit(control.load, 0.0)
        load_s = submit.signal(control.load, loaded) + control.load.prerecord_s
        if control.schedule_load_s is not None:
            load_s = control.schedule_load_s
        busy_s = (submit.cpu_busy + control.load.prerecord_s) / control.load_amortization
    load_share = load_s / control.load_amortization if control.load_amortization else 0.0
    if control.sequencer is None:
        return {"status": "charged", "style": control.style, "event_unit": "schedule load",
                "event_count": 1 / control.load_amortization if control.load else 0,
                "chain_count": int(bool(control.load)), "issue_interval_s": float(),
                "first_ready_s": load_s, "schedule_load_s": load_s, "host_busy_s": busy_s,
                "exposed_s": load_share, "controlled_elapsed_s": baseline * bubble + load_share,
                "stage_seconds": submit.first_stages if control.load else {},
                "sources": control.load.host_sources if control.load else {}, "missing": []}
    commands = ReadyCommands(control, count)
    elapsed, _ = schedule(hw, kernels, durations, comm_overlap, with_launch=False,
                         resource_times=resource_times, commands=commands, visibility=visibility)
    host = control.host
    seq = control.sequencer
    limits = {"sequencer": seq.interval_s}
    if host and not host.graph:
        request_s = sum(host.request_packets_s)
        response_s = sum(host.response_packets_s)
        dma_limit = (request_s + response_s + len(host.request_packets_s) *
                     (2 * host.propagation_s + host.completion_visibility_s)) / host.dma_slots
        limits.update(cpu=host.cpu_s, host_to_device_wire=host.doorbell_s + response_s,
                      device_to_host_wire=request_s, dma_slots=dma_limit)
    interval = max(limits.values())
    service = {"seconds_per_issue": limits,
               "binding_limits": [name for name, seconds in limits.items() if seconds == interval]}
    if host and not host.graph and host.issue_flit_bytes is not None:
        host_to_device_bytes, device_to_host_bytes = host.issue_flit_bytes
        service["wire_intake_scope"] = "Recurring issue traffic | Chain-end completion is charged separately"
        service["wire_intake_bytes_per_s"] = {
            "host_to_device": host_to_device_bytes / interval,
            "device_to_host": device_to_host_bytes / interval,
        }
    elapsed = max(elapsed, commands.final_signal)
    return {"status": "charged", "style": control.style, "event_unit": "sequencer command",
            "event_count": commands.count, "launch_count": commands.launches, "chain_count": len(commands.chain_first),
            "issue_interval_s": interval, "issue_service": service, "first_ready_s": commands.chain_first[0],
            "chain_first_ready_s": commands.chain_first, "clock_ghz": seq.clock_ghz,
            "local_s": commands.count * seq.latency_s, "completion_count": commands.signals,
            "host_busy_s": commands.submission.cpu_busy, "exposed_s": (elapsed - baseline) * bubble,
            "controlled_elapsed_s": elapsed * bubble, "pre_record_cpu_s": host.prerecord_s if host else 0.0,
            "cpu_instructions_per_launch": host.cpu_instructions if host else 0,
            "cpu_line_accesses_per_launch": host.cpu_accesses if host else 0,
            "stage_seconds": {**commands.submission.first_stages, "sequencer_issue_s": seq.latency_s,
                              "completion_return_s": (host.completion_s + host.propagation_s
                                  + host.completion_visibility_s) if host and host.completion_s else float()},
            "dma_round_trips": commands.submission.dma_round_trips,
            "sources": {**(host.host_sources if host else {}), "sequencer": seq.source}, "missing": []}
