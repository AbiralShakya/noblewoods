"""Routed PULP CDC FIFO timing, stream and state-power evidence."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from math import ceil, floor, fsum, isfinite, log

from noblewoods._resources import resource_path


FILE = "nangate45_pulp_fifo.json"
SHA256 = "aafb19736f0fd95ff2eb9b910dacffcdfa2d542f2c3835cee440ce1a825f76bb"
SCOPE = ("Isolated Nangate45 typical-corner lane with extracted parasitics and zero-delay gate activity. "
         "Power measurements describe exact capture windows; absolute rail energy is unqualified.")
POWER_BASIS = ("Gross routed idle and traffic state power for every lane while it holds a word: one Nangate45 "
               "CLKGATETST_X1 on each lane clock gates it otherwise, leaving lane leakage and the gating cells. "
               "A common clock multiplier scales switched power at fixed voltage. "
               "Power sensitivity scales the gross estimate by 0.5 and 1.5 at fixed clocks and mapping.")
SPLIT_FILE = "nangate45_pulp_fifo_power_split.json"
FIELD = "hardware.clock_domains.crossing"
PS = 1e-12


@dataclass(frozen=True)
class OperatingPoint:
    routed_database_sha256: str
    width_bits: int
    storage_depth: int
    synchronizer_stages: int
    write_period_ps: int
    read_period_ps: int


@dataclass(frozen=True)
class ActivityWindow:
    state: str
    phase_ps: int
    start_ps: int
    duration_ps: int
    accepted_writes: int
    consumed_reads: int
    initial_occupancy: int
    final_occupancy: int
    vcd_sha256: str

    @property
    def end_ps(self):
        return self.start_ps + self.duration_ps


@dataclass(frozen=True)
class StatePower:
    point: OperatingPoint
    activity: ActivityWindow
    dynamic_w: float
    leakage_w: float
    receipt_sha256: str
    contrast_sha256: str

    def __post_init__(self):
        window = self.activity
        depth = self.point.storage_depth
        if (window.duration_ps <= 0 or window.start_ps < 0
                or min(window.accepted_writes, window.consumed_reads) < 0
                or window.accepted_writes > ceil(window.duration_ps / self.point.write_period_ps)
                or window.consumed_reads > ceil(window.duration_ps / self.point.read_period_ps)
                or not 0 <= window.initial_occupancy <= depth
                or not 0 <= window.final_occupancy <= depth
                or window.initial_occupancy + window.accepted_writes - window.consumed_reads != window.final_occupancy
                or any(not isfinite(watts) or watts < 0 for watts in (self.dynamic_w, self.leakage_w))):
            raise ValueError(f"{FIELD}: invalid measured FIFO state interval")

    @property
    def energy_j(self):
        return (self.dynamic_w + self.leakage_w) * (self.activity.duration_ps * PS)


@dataclass(frozen=True)
class RoutedEvidence:
    point: OperatingPoint
    cell_area_um2: float
    core_area_um2: float
    timing_sha256: str
    ready_fraction: float
    first_word_latency_ps: tuple[int, ...]
    states: tuple[StatePower, ...]

    def estimate_energy_j(self, point, windows, *, start_ps, end_ps):
        """Estimate one lane over an exactly covered, contiguous capture timeline."""
        if point != self.point:
            raise ValueError(f"{FIELD}: FIFO route, geometry or directed clock pair differs from the capture")
        windows = tuple(windows)
        measurements = {state.activity: state for state in self.states}
        boundary = start_ps
        previous = None
        energy = []
        for window in windows:
            if window.start_ps != boundary or (previous is not None and (
                    window.phase_ps != previous.phase_ps or window.initial_occupancy != previous.final_occupancy)):
                raise ValueError(f"{FIELD}: FIFO intervals must partition the lane timeline at one clock phase")
            if window not in measurements:
                raise ValueError(f"{FIELD}: no power capture matches this FIFO workload interval")
            energy.append(measurements[window].energy_j)
            boundary, previous = window.end_ps, window
        if boundary != end_ps or not windows:
            raise ValueError(f"{FIELD}: measured FIFO intervals must cover the entire requested lane timeline")
        return fsum(energy)

    def estimate_lane_bank_energy_j(self, point, timelines, *, lane_demands, start_ps, end_ps):
        """Price a bank of simultaneously enabled lanes over a complete visit.

        Timelines are keyed by the physical lane index, including empty lanes.
        The visit owns both the accepted writes and the consumed reads.
        """
        if not lane_demands or timelines.keys() != set(range(len(lane_demands))):
            raise ValueError(f"{FIELD}: FIFO power requires a timeline for every installed lane")
        energy = []
        for index, words in enumerate(lane_demands):
            windows = tuple(timelines[index])
            energy.append(self.estimate_energy_j(point, windows, start_ps=start_ps, end_ps=end_ps))
            if (windows[0].initial_occupancy or windows[-1].final_occupancy
                    or sum(window.accepted_writes for window in windows) != words
                    or sum(window.consumed_reads for window in windows) != words):
                raise ValueError(f"{FIELD}: FIFO lane {index} must reconcile all scheduled writes and reads "
                                 "from empty through drain")
        return fsum(energy)


def signed_contrast_pj_per_read(idle, busy):
    """Return signed dynamic, leakage and total differences over a matched window."""
    a, b = idle.activity, busy.activity
    if (idle.point != busy.point or idle.contrast_sha256 != busy.contrast_sha256
            or a.state != "idle" or b.state != "busy"
            or (a.phase_ps, a.start_ps, a.duration_ps) != (b.phase_ps, b.start_ps, b.duration_ps)
            or any((a.accepted_writes, a.consumed_reads, a.initial_occupancy, a.final_occupancy))
            or b.consumed_reads <= 0):
        raise ValueError(f"{FIELD}: FIFO contrast requires matched empty-idle and observed-read windows")
    scale = b.duration_ps / b.consumed_reads
    dynamic = (busy.dynamic_w - idle.dynamic_w) * scale
    leakage = (busy.leakage_w - idle.leakage_w) * scale
    return dynamic, leakage, dynamic + leakage


def _record():
    from noblewoods.techpack import data_file

    return _record_from(str(data_file("openroad.pulp_fifo")))


@lru_cache
def _record_from(path_str):
    try:
        raw = Path(path_str).read_bytes()
    except FileNotFoundError as error:
        raise ValueError(f"{FIELD}: missing routed PULP FIFO evidence") from error
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"{FIELD}: routed PULP FIFO evidence identity mismatch")
    return json.loads(raw)


@lru_cache
def internal_fractions():
    """Internal share of the charged routed-lane dynamic power at each reference write/read period pair.

    OpenSTA's report_power splits dynamic power into cell internal power and net switching power
    (C x VDD^2 x activity). The split record must reproduce the lane record's idle captures exactly.
    """
    from noblewoods.techpack import data_file

    split = json.loads(data_file("openroad.pulp_fifo_split").read_text())
    lane = _record()
    if split["lane_record_sha256"] != SHA256:
        raise ValueError(f"{FIELD}: the routed FIFO power split names a different lane record")
    arms = {(row["write_period_ps"], row["read_period_ps"]): row["idle"] for row in split["pairs"]}
    fractions = {}
    for row in lane["pairs"]:
        periods = (row["write_period_ps"], row["read_period_ps"])
        for capture in row["captures"]:
            arm = arms.get(periods)
            dynamic = arm and arm["internal_w"] + arm["switching_w"]
            if not arm or abs(dynamic - capture["idle"]["dynamic_w"]) > 1e-9 * dynamic:
                raise ValueError(f"{FIELD}: the routed FIFO power split does not reproduce the idle capture "
                                 f"at {periods[0]}/{periods[1]} ps")
            fractions[periods] = arm["internal_w"] / dynamic
    return fractions


def max_word_bits():
    return _record()["width_bits"]


def _states(point, captures):
    for capture in captures:
        for label in ("idle", "busy"):
            arm = capture[label]
            workload = ActivityWindow(
                label, capture["phase_ps"], capture["window_start_ps"], capture["window_ps"],
                arm["accepted_writes"], arm["consumed_reads"], arm["initial_occupancy"],
                arm["final_occupancy"], arm["vcd_sha256"],
            )
            yield StatePower(point, workload, arm["dynamic_w"], arm["leakage_w"], arm["receipt_sha256"],
                             capture["contrast_sha256"])


def _point(width_bits, depth, stages, writer_ghz, reader_ghz, *, timing_only):
    data = _record()
    geometry = (data["width_bits"], data["storage_depth"], data["synchronizer_stages"])
    if (width_bits, depth, stages) != geometry:
        return None
    requested = tuple(floor(1000 / ghz) for ghz in (writer_ghz, reader_ghz))
    for row in data["pairs"]:
        periods = (row["write_period_ps"], row["read_period_ps"])
        exact = (writer_ghz, reader_ghz) == tuple(1000 / period for period in periods)
        if exact or timing_only and requested == periods:
            operating_point = OperatingPoint(data["netlist_hashes"]["routed.odb"], *geometry, *periods)
            return RoutedEvidence(
                operating_point, data["cell_area_um2"], data["core_area_um2"], row["log_sha256"],
                min(1.0, *(sample["ready_fraction_of_slower_clock"] for sample in row["streams"])),
                tuple(sample["single"]["first_word_latency_ps"] for sample in row["streams"]),
                tuple(_states(operating_point, row["captures"])) if exact else (),
            )

def point(width_bits, depth, stages, writer_ghz, reader_ghz, *, timing_only=False):
    """Find the exact capture or its conservative integer-ps STA constraints."""
    evidence = _point(width_bits, depth, stages, writer_ghz, reader_ghz, timing_only=timing_only)
    if evidence is None:
        raise ValueError(f"{FIELD}: no routed PULP FIFO evidence for {width_bits} bits, "
                         f"depth {depth}, {stages} synchronizer stages and write/read periods "
                         f"{1000 / writer_ghz:.12g}/{1000 / reader_ghz:.12g} ps (no exact routed match)")
    return evidence


@dataclass(frozen=True)
class LaneEstimate:
    cell_area_um2: float
    dynamic_w: float
    leakage_w: float
    geometry_scale: float
    reference_periods_ps: tuple[int, int]
    edge_rate_scale: tuple[float, float]
    internal_fraction: float | None = None


@lru_cache
def estimate_lane(depth, stages, writer_ghz, reader_ghz):
    """Scale a full routed lane with structural counts and directed edge rates."""
    data = _record()
    # One local Gray register plus the remote pointer synchronizer on each side.
    reference_depth = data["storage_depth"]
    geometry = max(1.0, depth / reference_depth,
                   depth.bit_length() * (stages + 1)
                   / (reference_depth.bit_length() * (data["synchronizer_stages"] + 1)))
    # Use the directed reference needing the least change in writer/reader ratio.
    clock_ratio = log(writer_ghz) - log(reader_ghz)
    row = min((row for row in data["pairs"] if row["captures"]),
              key=lambda row: abs(clock_ratio - log(row["read_period_ps"] / row["write_period_ps"])))
    periods = (row["write_period_ps"], row["read_period_ps"])
    scales = (writer_ghz * (periods[0] / 1000), reader_ghz * (periods[1] / 1000))
    arms = [capture[state] for capture in row["captures"] for state in ("idle", "busy")]
    # The gross samples do not split switched capacitance by clock. For a fixed
    # nonnegative partition, using the larger edge-rate ratio covers either side.
    charged = max((capture[state] for capture in row["captures"] for state in ("idle", "busy")),
                  key=lambda arm: arm["dynamic_w"])
    # The split is recorded for the idle arm; a busy-arm maximum has no recorded split.
    internal = internal_fractions()[periods] if any(charged is capture["idle"] for capture in row["captures"]) else None
    return LaneEstimate(data["cell_area_um2"] * geometry,
                        max(arm["dynamic_w"] for arm in arms) * max(scales) * geometry,
                        max(arm["leakage_w"] for arm in arms) * geometry, geometry, periods, scales, internal)


def timing_point(width_bits, depth, stages, writer_ghz, reader_ghz):
    """Return a directed STA match when the routed geometry and constraints apply."""
    return _point(width_bits, depth, stages, writer_ghz, reader_ghz, timing_only=True)


@lru_cache
def sampled_ready_fraction():
    return min(1.0, *(sample["ready_fraction_of_slower_clock"]
                      for row in _record()["pairs"] for sample in row["streams"]))
