"""Technology-derived stream and gather DRAM service bounds.

Saturating bank-striped controller model. It distinguishes command resources,
DQ turnaround, and the time needed to recycle an individual bank. Vendor or
archived timing constraints set rates; reported GPU throughput is not an input.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Mapping, NamedTuple

from noblewoods.spec import parse_bytes, load_yaml


BITS_PER_BYTE = 8
NANOSECONDS_PER_SECOND = 1e9
PICOSECONDS_PER_NANOSECOND = 1000


class DRAMTimingError(ValueError):
    """Timing constraints leave no service interval for payload traffic."""


class DirectionBytes(NamedTuple):
    read_bytes: float
    write_bytes: float

    @property
    def bytes(self) -> float:
        return self.read_bytes + self.write_bytes


@lru_cache
def _catalog() -> dict:
    return load_yaml(Path(__file__).with_name("presets") / "memory" / "dram_timing.yaml")


def _positive(label: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return float(value)


def _fraction(label: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be in [0, 1]")
    return float(value)


def _whole(label: str, value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


@lru_cache
def _archive(name: str) -> dict:
    from noblewoods.backends.ramulator import load_table

    return load_table(name)


def _archive_timing(table: dict, clock_ns: float) -> dict:
    # Archive values here are resolved command-clock ticks. Array timings
    # retain their reference duration; column timing follows command cycles.
    ticks = table["resolved_timing"]
    ref_clock = ticks["tCK_ps"] / PICOSECONDS_PER_NANOSECOND

    def array(field: str, fallback: str | None = None) -> float:
        return ticks[field if field in ticks else fallback] * ref_clock

    def command(field: str, fallback: str | None = None) -> float:
        return ticks[field if field in ticks else fallback] * clock_ns

    out = {
        "tRCD_read": array("nRCDRD", "nRCD"),
        "tRCD_write": array("nRCDWR", "nRCD"),
        "tRAS": array("nRAS"),
        "tRP": array("nRP"),
        "tRC": array("nRC"),
        "tRTP": array("nRTPL", "nRTP"),
        "tWR": array("nWR"),
        "tCL": array("nCL"),
        "tCWL": array("nCWL"),
        "tFAW": array("nFAW"),
        "tRRD_S": array("nRRDS"),
        "tRRD_L": array("nRRDL"),
        "tCCD_S": command("nCCDS"),
        "tCCD_L": command("nCCDL"),
        "tCCD_write_S": command("nCCDS_WR", "nCCDS"),
        "tCCD_write_L": command("nCCDL_WR", "nCCDL"),
        "tWTR_S": array("nWTRS"),
        "tWTR_L": array("nWTRL"),
        "tRFC_all": array("nRFC"),
        "tREFI": array("nREFI"),
    }
    if "nRTW" in ticks:
        out["tRTW"] = array("nRTW")
    else:
        # LPDDR5 and HBM3 expose separate command and I/O cycles. This is
        # completed from read/write data latency and burst length below.
        out["tRTW"] = float()
    if "nRFCpb" in ticks:
        out["tRFC_bank"] = array("nRFCpb")
        out["tREFI_bank_command"] = array("nREFIpb")
        out["tRREFD"] = array("nRREFD", "nPBR2PBR")
    return out


def _archive_organization(sku: dict, table: dict) -> dict:
    org = table["resolved_org"]
    pc = org.get("pseudochannel", 1)
    ranks = org.get("sid", org.get("rank", 1))
    data_bits = org["dq"] if pc > 1 else org["channel_width"]
    cycles = table["resolved_timing"]
    pin_rate = cycles["rate"] / PICOSECONDS_PER_NANOSECOND
    clock_ns = cycles["tCK_ps"] / PICOSECONDS_PER_NANOSECOND
    beats_per_clock = round(pin_rate * clock_ns)
    burst_clocks = cycles["nBL"] if "nBL" in cycles else cycles["nBL_min"]
    burst_bytes = burst_clocks * beats_per_clock * data_bits // BITS_PER_BYTE
    return {
        "channels_per_instance": sku.get("channels_per_instance", table["definition"].get("stack_channels", 1)),
        "pseudochannels_per_channel": pc,
        "bits_per_pseudochannel": data_bits,
        "banks_per_pseudochannel": ranks * org["bankgroup"] * org["bank"],
        "bank_groups": org["bankgroup"],
        "page_bytes": org["column"] * data_bits // BITS_PER_BYTE,
        "burst_bytes": burst_bytes,
        "pin_transfers_per_clock": beats_per_clock,
        "shared_row_and_column_bus": pc == 1,
    }


def _organization(sku: dict, io_bits: int | None, instance_capacity_bytes: float | None,
                  table: dict | None) -> tuple[dict, int]:
    if table:
        result = _archive_organization(sku, table)
    else:
        result = {key: sku[key] for key in ("bits_per_pseudochannel", "pseudochannels_per_channel",
                                           "banks_per_pseudochannel", "bank_groups", "pin_transfers_per_clock")}
        result["channels_per_instance"] = sku.get("channels_per_instance", 1)
        dense = ("dense_page_from" in sku and instance_capacity_bytes is not None
                 and instance_capacity_bytes >= parse_bytes(sku["dense_page_from"]))
        result["page_bytes"] = parse_bytes(sku["dense_page_bytes"] if dense else sku["page_bytes"])
        result["burst_bytes"] = sku["prefetch_beats"] * result["bits_per_pseudochannel"] // BITS_PER_BYTE
        result["shared_row_and_column_bus"] = True
    channel_bits = result["bits_per_pseudochannel"] * result["pseudochannels_per_channel"]
    if io_bits is None:
        io_bits = channel_bits * result["channels_per_instance"]
    else:
        _whole("DRAM instance data pins", io_bits)
        if io_bits % channel_bits:
            raise ValueError(f"{io_bits} data pins cannot populate {channel_bits}-bit DRAM channels")
    result["channels_per_instance"] = io_bits // channel_bits
    result["pseudochannels_per_instance"] = result["channels_per_instance"] * result["pseudochannels_per_channel"]
    if table:
        result["reference_rows_per_bank"] = table["resolved_org"]["row"]
    if instance_capacity_bytes is not None:
        result["modeled_rows_per_bank_from_capacity"] = instance_capacity_bytes / (
            result["page_bytes"] * result["pseudochannels_per_instance"] * result["banks_per_pseudochannel"])
    return result, io_bits


def _device_timing(sku: dict, org: dict, clock_ns: float, table: dict | None,
                   instance_capacity_bytes: float | None) -> dict:
    if table:
        return _archive_timing(table, clock_ns)
    if "timing_proxy" in sku:
        archive = _archive(sku["timing_proxy"])
        proxy_ns = archive["resolved_timing"]["tCK_ps"] / PICOSECONDS_PER_NANOSECOND
        out = _archive_timing(archive, proxy_ns)
        capacity = parse_bytes(sku["bank_capacity"]) * org["pseudochannels_per_instance"]
        if instance_capacity_bytes is not None:
            capacity = instance_capacity_bytes
        rows_per_bank = capacity / (org["page_bytes"] * org["pseudochannels_per_instance"])
        out["tRFC_bank"] = out["tRC"]
        out["tREFI"] = sku["refresh_window_ns"] / rows_per_bank
        out["tREFI_bank_command"] = out["tREFI"]
        out.pop("tRREFD", None)    # one bank per channel has no other bank to activate during refresh
        out["tCCD_S"] = out["tCCD_L"] = out["tCCD_write_S"] = out["tCCD_write_L"] = clock_ns
        return out
    out = dict(sku["timing_ns"])
    for name, cycles in sku["timing_cycles"].items():
        cycles_ns = cycles * clock_ns
        if name.startswith("tWTR"):
            out[name] += cycles_ns
        else:
            out[name] = max(cycles_ns, out.get(name, float()))
    out["tCCD_write_S"] = out["tCCD_S"]
    out["tCCD_write_L"] = out["tCCD_L"]
    out["tREFI_bank_command"] = out["tREFI"] / sku["refresh_mode_per_bank_targets"]
    return out


def derive_dram_timing(
    technology: str,
    bandwidth_bytes_per_s: float,
    *,
    instances: int = 1,
    io_bits: int | None = None,
    instance_capacity_bytes: float | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict:
    """Resolve a DRAM instance organization and timing, for a tier of identical devices.

    The bandwidth is aggregate rated DQ across the stated number of instances;
    `io_bits` and `instance_capacity_bytes` describe one instance. Accepted
    overrides are `timings_ns`, `read_write_run_bursts`, `refresh_mode`,
    `refresh_rate_multiplier`, and `random_row_hit_fraction`.
    """
    sku = _catalog()["devices"].get(technology)
    if sku is None:
        raise ValueError(f"DRAM timing has no device profile for {technology!r}")
    _positive("rated DRAM bandwidth", bandwidth_bytes_per_s)
    _whole("DRAM instances", instances)
    if instance_capacity_bytes is not None:
        _positive("DRAM instance capacity", instance_capacity_bytes)
    table = _archive(sku["archive"]) if "archive" in sku else None
    org, io_bits = _organization(sku, io_bits, instance_capacity_bytes, table)
    pin_rate_gbps = bandwidth_bytes_per_s * BITS_PER_BYTE / (instances * io_bits * NANOSECONDS_PER_SECOND)
    clock_ns = org["pin_transfers_per_clock"] / pin_rate_gbps
    timings = _device_timing(sku, org, clock_ns, table, instance_capacity_bytes)
    burst = org["burst_bytes"] * BITS_PER_BYTE / (org["bits_per_pseudochannel"] * pin_rate_gbps)
    if not timings["tRTW"]:
        # Ensure the write data starts after the read burst, allowing one
        # command clock for the DQ driver/receiver direction to change.
        timings["tRTW"] = max(0, timings["tCL"] - timings["tCWL"] + burst + clock_ns)
    controller = _catalog()["controller"]
    mode = sku["refresh_mode"]
    timing_record = {
        "technology": technology, "organization": org, "instances": instances,
        "io_bits_per_instance": io_bits, "instance_capacity_bytes": instance_capacity_bytes,
        "pin_rate_gbps": pin_rate_gbps, "clock_ns": clock_ns, "burst_ns": burst,
        "timings_ns": timings, "refresh_mode": mode,
        "refresh_rate_multiplier": controller["reference_refresh_rate_multiplier"],
        "random_row_hit_fraction": controller["scattered_row_reuse_fraction"], "read_write_run_bursts": None,
        "activates_per_tFAW": controller["activates_per_tFAW"],
        "source": sku["source"], "assumptions": [
            controller["policy"],
            "Contiguous allocations start on stripe boundaries and cycle through the pseudochannels. "
            "Finite streams use the busiest pseudochannel, with independent allocations conservatively mapped "
            "to the same starting pseudochannel. Each allocation rounds to bursts and opens rows separately. "
            "Finite gathers cycle padded stripes across pseudochannels in extent order. "
            "Each stripe starts a cold page run. Actual address conflicts require a request trace.",
            "Refresh removes its bank occupancy at fixed striping; row-command spacing also uses any stated refresh-to-ACT interval.",
            "When a device lacks tRTW, the model requires DQ nonoverlap and a one-command-clock direction guard.",
            "HBM pseudochannels have independent data wires and share the physical channel command rate.",
            "Capacity-derived rows count addressable storage at the stated page width; the reference bank organization "
            "and density-dependent timing bins remain the cited device or simulator proxy.",
        ],
    }
    if sku.get("caveat"):
        timing_record["assumptions"].append(sku["caveat"])
    if "timing_proxy" in sku:
        timing_record["device_array_timing_proxy"] = sku["timing_proxy"]
    options = dict(overrides or {})
    if unknown := set(options) - {"timings_ns", "refresh_mode", "refresh_rate_multiplier",
                                  "random_row_hit_fraction", "read_write_run_bursts"}:
        raise ValueError(f"unknown DRAM timing overrides {sorted(unknown)}")
    changed = options.pop("timings_ns", {})
    if not isinstance(changed, Mapping) or (set(changed) - timings.keys()):
        raise ValueError(f"DRAM timings_ns overrides must name known timings {sorted(timings)}")
    for name, value in changed.items():
        timings[name] = _positive(name, value)
    timing_record.update(options)
    _positive("refresh_rate_multiplier", timing_record["refresh_rate_multiplier"])
    _fraction("random_row_hit_fraction", timing_record["random_row_hit_fraction"])
    if timing_record["read_write_run_bursts"] is not None:
        _whole("read_write_run_bursts", timing_record["read_write_run_bursts"])
    refresh_mode = timing_record["refresh_mode"]
    if refresh_mode not in ("all_bank", "per_bank", "array_rows"):
        raise ValueError("DRAM refresh_mode must be all_bank, per_bank or array_rows")
    if refresh_mode != "all_bank" and "tRFC_bank" not in timings:
        raise ValueError(f"{technology} has no per-bank refresh timing in this profile")
    if changed or options:
        timing_record["assumptions"].append("User-supplied timing and controller settings override the default profile.")
    return timing_record


def _blend(read_fraction: float, read: float, write: float) -> float:
    return read_fraction * read + (1 - read_fraction) * write


def _gather_stripes(level: Any, row_bytes: float) -> tuple[int, int, int, int]:
    """Whole stripes, bursts per stripe, terminal stripe bursts, and bursts per page."""
    row = _positive("gather row bytes", row_bytes)
    org = level.dram_timing["organization"]
    stripe = level.channel_interleave_bytes or org["page_bytes"]
    full, tail = divmod(row, stripe)
    burst = org["burst_bytes"]
    return int(full), math.ceil(stripe / burst), math.ceil(tail / burst), math.ceil(org["page_bytes"] / burst)


def gather_layout(level: Any, row_bytes: float) -> dict:
    """Physical burst bytes and activation count for one logical gathered row."""
    full, stripe, tail, page = _gather_stripes(level, row_bytes)
    bursts = full * stripe + tail
    activations = full * math.ceil(stripe / page) + math.ceil(tail / page)
    return {
        "payload_bytes": float(row_bytes),
        "wire_bytes": bursts * level.dram_timing["organization"]["burst_bytes"],
        "activations": activations,
        "mean_bursts_per_activation": bursts / activations,
    }


def gather_extent(level: Any, row_bytes: float, payload_bytes: float) -> tuple[float, int]:
    """Round the full rows and remaining useful bytes of one gather allocation."""
    complete, tail = divmod(payload_bytes, row_bytes)
    tolerance = math.ulp(payload_bytes)
    if tail and row_bytes - tail <= tolerance:
        complete, tail = complete + 1, 0
    if complete and tail <= tolerance:
        tail = 0
    layout = gather_layout(level, row_bytes)
    wire = complete * layout["wire_bytes"]
    activations = int(complete) * layout["activations"]
    if tail:
        tail_layout = gather_layout(level, tail)
        wire += tail_layout["wire_bytes"]
        activations += tail_layout["activations"]
    return wire, activations


def _wire_bursts(size: float, burst: int) -> int:
    return max(1, math.ceil(math.nextafter(size / burst, -math.inf)))


class GatherAllocation(NamedTuple):
    row_bytes: float
    payload_bytes: float
    wire_bytes: float
    activations: int


def gather_read_allocations(level: Any, traffic: Any) -> tuple[GatherAllocation, ...]:
    """Physical gather extents, keeping each independently addressed tail."""
    if traffic.gather_reads:
        return tuple(GatherAllocation(row, size, *gather_extent(level, row, size))
                     for row, size in traffic.gather_reads)
    if not traffic.random or not traffic.read_bytes:
        return ()
    burst = level.dram_timing["organization"]["burst_bytes"]
    row = traffic.row_bytes or level.access_granularity_bytes or burst
    full, stripe, tail, page = _gather_stripes(level, row)
    row_bursts = full * stripe + tail
    wire = _wire_bursts(traffic.read_bytes, burst)
    complete, remainder = divmod(wire, row_bursts)
    extra, final_tail = divmod(remainder, stripe)
    activations = ((complete * full + extra) * math.ceil(stripe / page)
                   + complete * math.ceil(tail / page) + math.ceil(final_tail / page))
    payload = traffic.read_bytes * row / (row_bursts * burst)
    return (GatherAllocation(row, payload, wire * burst, activations),)


def _remaining_stream_read(traffic: Any, gathers: tuple[GatherAllocation, ...]) -> float:
    if not traffic.gather_reads and traffic.random:
        return 0
    return max(0, traffic.read_bytes - sum(part.wire_bytes for part in gathers))


def _gather_channel_stripes(geometry, wire_bursts: int, channels: int):
    """Count equal-sized extents by channel without iterating over requested rows."""
    full, stripe, tail, _ = geometry
    rows, remainder = divmod(wire_bursts, full * stripe + tail)
    row_stripes = full + bool(tail)
    final_full, final_tail = divmod(remainder, stripe)
    common, extra = divmod(rows * row_stripes + final_full, channels)
    tail_counts = [0] * channels
    if tail:
        period = channels // math.gcd(row_stripes, channels)
        common_tails, extra_tails = divmod(rows, period)
        for index in range(min(rows, period)):
            channel = ((index + 1) * row_stripes - 1) % channels
            tail_counts[channel] = common_tails + (index < extra_tails)
    for channel, tails in enumerate(tail_counts):
        yield (
            (stripe, common + (channel < extra) - tails),
            (tail, tails),
            (final_tail, int(final_tail > 0 and channel == extra)),
        )


def _gather_channel_runs(geometry, allocations, burst, channels):
    """Place independent gather extents using the channel rotor for a row-size group."""
    channel_runs: list[dict[int, int]] = [{} for _ in range(channels)]
    offset = 0
    for size in allocations:
        assigned_stripes = 0
        count = _wire_bursts(size, burst)
        for index, extents in enumerate(_gather_channel_stripes(geometry, count, channels)):
            runs = channel_runs[(index + offset) % channels]
            for length, copies in extents:
                if copies:
                    runs[length] = runs.get(length, 0) + copies
                    assigned_stripes += copies
        offset = (offset + assigned_stripes) % channels
    return channel_runs


def _stream_geometry(level: Any) -> tuple[float, int, int]:
    record = level.dram_timing
    org = record["organization"]
    burst = org["burst_bytes"]
    return level.channel_interleave_bytes or burst, burst, org["pseudochannels_per_instance"] * record["instances"]


def _stream_channel_bytes(size: float, stripe: float, channels: int) -> tuple[int, int, float]:
    """Complete stripes common to every channel, extra full stripes, and the tail."""
    full, tail = divmod(size, stripe)
    common, extra = divmod(int(full), channels)
    return common, extra, tail


def stream_activation_count(level: Any, size: float, page_bytes: float) -> int:
    """Count channel-local pages touched by a contiguous, row-aligned allocation."""
    stripe, _, channels = _stream_geometry(level)
    common, extra, tail = _stream_channel_bytes(size, stripe, channels)
    base = common * stripe
    return (extra * _stream_pages(base + stripe, page_bytes)
            + _stream_pages(base + tail, page_bytes)
            + (channels - extra - 1) * _stream_pages(base, page_bytes))


def _stream_pages(size: float, page_bytes: float) -> int:
    return math.ceil(size / page_bytes)


def stream_dq_bytes(level: Any, payload: DirectionBytes) -> DirectionBytes:
    """Round each direction assuming burst-aligned channel stripe starts."""
    stripe, burst, _ = _stream_geometry(level)

    def round_direction(size: float) -> float:
        stripes, tail = divmod(size, stripe)
        return burst * (stripes * math.ceil(stripe / burst) + math.ceil(tail / burst))

    return DirectionBytes(round_direction(payload.read_bytes), round_direction(payload.write_bytes))


def logical_access_bytes(level: Any, traffic: Any) -> DirectionBytes:
    """Useful bytes cross the controller, even when a gather moved complete DQ bursts."""
    if not level.dram_timing or not traffic.random:
        return DirectionBytes(traffic.read_bytes, traffic.write_bytes)
    gathers = gather_read_allocations(level, traffic)
    read = _remaining_stream_read(traffic, gathers) + sum(part.payload_bytes for part in gathers)
    return DirectionBytes(read, traffic.write_bytes)


def memory_access_directions(level: Any, traffic) -> list[tuple[DirectionBytes, DirectionBytes]]:
    """Useful and DQ byte counts per independently addressed access."""
    directions = []
    for access in traffic:
        if not level.dram_timing:
            useful = DirectionBytes(access.read_bytes, access.write_bytes)
            directions.append((useful, useful))
            continue
        gathers = gather_read_allocations(level, access)
        stream = _remaining_stream_read(access, gathers)
        useful = DirectionBytes(stream + sum(part.payload_bytes for part in gathers), access.write_bytes)
        wire = stream_dq_bytes(level, DirectionBytes(stream, access.write_bytes))
        wire = DirectionBytes(wire.read_bytes + sum(part.wire_bytes for part in gathers), wire.write_bytes)
        directions.append((useful, wire))
    return directions

def is_dram_attachment(level: Any, index: int) -> bool:
    """The first link outside an on-die tier carries the data bus's complete bursts."""
    return bool(level.dram_timing) and not index and level.location != "on_die"


def _pattern_constraints(record: Mapping[str, Any], pattern: str, read_fraction: float,
                         row_payload: float, bursts: float, banks_active: int, ratio: float) -> dict:
    t = record["timings_ns"]
    org = record["organization"]
    clock = record["clock_ns"]
    burst = record["burst_ns"] / ratio
    random = pattern == "random"
    groups = org["bank_groups"]
    same_group = 1 / groups if random or groups == 1 else float()
    miss = 1 - record["random_row_hit_fraction"] if random else 1.0
    read_cadence = _blend(same_group, t["tCCD_L"], t["tCCD_S"])
    write_cadence = _blend(same_group, t["tCCD_write_L"], t["tCCD_write_S"])
    read_issue = max(burst, read_cadence)
    write_issue = max(burst, write_cadence)
    read_end = t["tRCD_read"] + (bursts - 1) * read_issue + t["tRTP"]
    write_end = t["tRCD_write"] + (bursts - 1) * write_issue + t["tCWL"] + burst + t["tWR"]
    bank_read = max(t["tRC"], t["tRP"] + max(t["tRAS"], read_end))
    bank_write = max(t["tRC"], t["tRP"] + max(t["tRAS"], write_end))
    # Each mixed run drains one page/chunk by default. Each write run produces
    # one read-to-write and one write-to-read transition in the steady stream.
    run = record["read_write_run_bursts"] or bursts
    turn_count = min(read_fraction, 1 - read_fraction) / run
    read_to_write = max(0, t["tRTW"] + t["tCWL"] - t["tCL"] - burst)
    write_to_read = _blend(same_group, t["tWTR_L"], t["tWTR_S"]) + t["tCL"]
    turnaround = turn_count * (read_to_write + write_to_read)

    per_bank = record["refresh_mode"] != "all_bank"
    refresh_duration = t["tRFC_bank" if per_bank else "tRFC_all"]
    interval = t["tREFI"]
    refresh_fraction = record["refresh_rate_multiplier"] * refresh_duration / interval
    if not 0 <= refresh_fraction < 1:
        raise DRAMTimingError("DRAM refresh occupies its entire service interval; check tRFC, tREFI and refresh rate")
    refresh_command_fraction = float()
    if per_bank:
        refresh_command_fraction = record["refresh_rate_multiplier"] * t.get("tRREFD", 0) / (
            t["tREFI_bank_command"])
        if refresh_command_fraction >= 1:
            raise DRAMTimingError("per-bank refresh consumes the entire row command interval")

    act = max(_blend(same_group, t["tRRD_L"], t["tRRD_S"]), t["tFAW"] / record["activates_per_tFAW"])
    act *= org["pseudochannels_per_channel"] / (1 - refresh_command_fraction)
    ca = clock * org["pseudochannels_per_channel"]
    if org["shared_row_and_column_bus"]:
        # ACT and PRE share the command bus with every column command.
        ca *= 1 + 2 * miss / bursts
    return {
        "DQ burst": burst,
        "DQ turnaround": turnaround,
        "column cadence": _blend(read_fraction, read_cadence, write_cadence),
        "command bus": ca,
        "activation spacing": act * miss / bursts,
        "bank row cycle": _blend(read_fraction, bank_read, bank_write) * miss / (
            banks_active * bursts),
        "bank_row_read_ns": bank_read,
        "bank_row_write_ns": bank_write,
        "refresh_blocked_fraction": refresh_fraction,
        "refresh_command_fraction": refresh_command_fraction,
        "row_payload_bytes": row_payload,
        "bursts_per_row_run": bursts,
        "row_hit_fraction": 1 - miss / bursts,
        "same_bank_group_fraction": same_group,
        "direction_run_bursts": run,
    }


def _finite_stream_constraints(record, terms, busiest, dq_read_fraction):
    """Convert busiest-channel burst, command, and row work into per-burst costs."""
    org = record["organization"]
    timing = record["timings_ns"]
    burst_bytes = org["burst_bytes"]
    page_bytes = org["page_bytes"]
    total_bursts = sum(bursts for _, bursts, _ in busiest)
    page_counts = [0, 0]
    bank_work = longest_row = 0.0
    for size, _, read in busiest:
        full, tail = divmod(size, page_bytes)
        page_counts[0 if read else 1] += _stream_pages(size, page_bytes)
        cadence = timing["tCCD_S" if read else "tCCD_write_S"]
        span = max(terms["DQ burst"], cadence)
        if read:
            recovery = timing["tRCD_read"] + timing["tRTP"]
        else:
            recovery = (timing["tRCD_write"] + timing["tCWL"] + terms["DQ burst"] + timing["tWR"])
        for copies, row in ((full, page_bytes), (bool(tail), tail)):
            if copies:
                occupancy = recovery + (math.ceil(row / burst_bytes) - 1) * span
                cycle = max(timing["tRC"], timing["tRP"] + max(timing["tRAS"], occupancy))
                bank_work += copies * cycle
                longest_row = max(longest_row, cycle)

    pages = sum(page_counts)
    avg_bursts = total_bursts / pages
    channels_per_bus = org["pseudochannels_per_channel"]
    clock = record["clock_ns"]
    terms["activation spacing"] *= terms["bursts_per_row_run"] / avg_bursts
    terms["command bus"] = channels_per_bus * clock
    if org["shared_row_and_column_bus"]:
        terms["command bus"] *= 1 + 2 / avg_bursts
    terms["bank row cycle"] = max(longest_row, bank_work / org["banks_per_pseudochannel"]) / total_bursts
    if not record["read_write_run_bursts"] and 0 < dq_read_fraction < 1:
        # Page runs per direction determine how many times the bus can change direction.
        terms["DQ turnaround"] *= (min(page_counts) / total_bursts /
                                   min(dq_read_fraction, 1 - dq_read_fraction) *
                                   terms["direction_run_bursts"])
    terms["bursts_per_row_run"] = avg_bursts
    terms["row_hit_fraction"] = 1 - 1 / avg_bursts


def _finite_gather_constraints(record, terms, geometry, allocations, channels, read_fraction):
    """Price the full bursts and cold-row work of the most loaded pseudochannels."""
    org = record["organization"]
    timing = record["timings_ns"]
    page = geometry[-1]
    banks = org["banks_per_pseudochannel"]
    miss = 1 - record["random_row_hit_fraction"]
    # All column commands within one row run target the same bank group.
    read_span = max(terms["DQ burst"], timing["tCCD_L"])
    write_span = max(terms["DQ burst"], timing["tCCD_write_L"])

    @lru_cache
    def row_cycle(bursts):
        read = timing["tRCD_read"] + (bursts - 1) * read_span + timing["tRTP"]
        write = (timing["tRCD_write"] + (bursts - 1) * write_span + timing["tCWL"]
                 + terms["DQ burst"] + timing["tWR"])
        return _blend(read_fraction, max(timing["tRC"], timing["tRP"] + max(timing["tRAS"], read)),
                      max(timing["tRC"], timing["tRP"] + max(timing["tRAS"], write)))

    active_channels = busiest = max_pages = longest_run = 0
    command_work = bank_work = 0.0
    channel_runs = _gather_channel_runs(geometry, allocations, org["burst_bytes"], channels)

    for extents in channel_runs:
        bursts = sum(length * count for length, count in extents.items())
        if not bursts:
            continue
        active_channels += 1
        busiest = max(busiest, bursts)
        row_runs: dict[int, int] = {}
        for length, count in extents.items():
            if count:
                full, tail = divmod(length, page)
                if full:
                    row_runs[page] = row_runs.get(page, 0) + full * count
                if tail:
                    row_runs[tail] = row_runs.get(tail, 0) + count
        pages = sum(row_runs.values())
        max_pages = max(max_pages, pages)
        longest_run = max(longest_run, max(row_runs))
        commands = bursts + (2 * miss * pages if org["shared_row_and_column_bus"] else 0)
        command_work = max(command_work, commands)
        # Some bank serves a whole number of the longest rows in each group of rows.
        prefix = 0
        total_cycles = 0.0
        for size, copies in sorted(row_runs.items(), reverse=True):
            cycle = row_cycle(size)
            prefix += copies
            total_cycles += copies * cycle
            bank_work = max(bank_work, ((prefix + banks - 1) // banks) * cycle)
        bank_work = max(bank_work, total_cycles / banks)

    terms["activation spacing"] *= terms["bursts_per_row_run"] * max_pages / busiest
    terms["command bus"] = record["clock_ns"] * org["pseudochannels_per_channel"] * command_work / busiest
    row_span = (longest_run - 1) * _blend(read_fraction, read_span, write_span) + terms["DQ burst"]
    terms["column cadence"] = max(terms["column cadence"], row_span / busiest)
    terms["bank row cycle"] = miss * bank_work / busiest
    return active_channels, min(banks, max_pages), busiest * org["burst_bytes"]


def dram_bandwidth(level: Any, pattern: str = "stream", *, read_fraction: float = 1.0,
                   row_bytes: float | None = None, stream_bytes: float | None = None,
                   stream_traffic: DirectionBytes | None = None,
                   random_wire_bytes: float | None = None,
                   refresh_scale: float = 1.0,
                   stream_allocations: tuple[DirectionBytes, ...] | None = None,
                   random_allocations: tuple[float, ...] | None = None) -> dict:
    """Rated and effective payload rate with a DRAM timing breakdown for one pattern."""
    record = level.dram_timing
    if not record:
        raise ValueError(f"memory tier {level.name!r} has no DRAM timing")
    read_fraction = _fraction("DRAM read byte fraction", read_fraction)
    org = record["organization"]
    row_payload = org["page_bytes"]
    utilization = float(True)
    bursts = math.ceil(row_payload / org["burst_bytes"])
    installed_channels = org["pseudochannels_per_instance"] * record["instances"]
    active_channels = installed_channels
    banks_active = org["banks_per_pseudochannel"]
    dq_read_fraction = read_fraction
    stream_wire = None
    busiest = []
    gather_geometry = None
    if pattern == "random":
        layout = gather_layout(level, row_bytes)
        row_payload = layout["payload_bytes"] / layout["activations"]
        bursts = layout["mean_bursts_per_activation"]
        utilization = layout["payload_bytes"] / layout["wire_bytes"]
        if random_wire_bytes is not None and random_allocations is None:
            random_allocations = (_positive("physical DRAM gather bytes", random_wire_bytes),)
        if random_allocations:
            burst = org["burst_bytes"]
            random_wire_bytes = sum(_wire_bursts(_positive("physical DRAM gather bytes", size), burst) * burst
                                    for size in random_allocations)
            gather_geometry = _gather_stripes(level, row_bytes)
    elif pattern == "stream" and (stream_bytes is not None or stream_traffic is not None
                                   or stream_allocations is not None):
        if stream_allocations is None:
            if stream_traffic is None:
                size = _positive("contiguous DRAM stream bytes", stream_bytes)
                stream_traffic = DirectionBytes(size * read_fraction, size * (1 - read_fraction))
            stream_allocations = (stream_traffic,)
        size = _positive("contiguous DRAM stream bytes", sum(part.bytes for part in stream_allocations))
        read_fraction = sum(part.read_bytes for part in stream_allocations) / size
        wire = [stream_dq_bytes(level, part) for part in stream_allocations]
        stream_wire = DirectionBytes(sum(part.read_bytes for part in wire), sum(part.write_bytes for part in wire))
        stripe, burst_bytes, _ = _stream_geometry(level)
        directions = [(count, rd) for part in stream_allocations
                      for count, rd in zip(part, (True, False)) if count]
        active_channels = min(installed_channels, math.ceil(max(count for count, _ in directions) / stripe))
        for count, rd in directions:
            common, extra, tail = _stream_channel_bytes(count, stripe, installed_channels)
            full = common + bool(extra)
            remainder = 0 if extra else tail
            busiest.append((full * stripe + remainder,
                            full * math.ceil(stripe / burst_bytes) + math.ceil(remainder / burst_bytes), rd))
        dq_read_fraction = (sum(count for _, count, rd in busiest if rd) /
                            sum(count for _, count, _ in busiest))
        row_payload = min(max(count for count, _, _ in busiest), row_payload)
        bursts = math.ceil(row_payload / burst_bytes)
        banks_active = min(banks_active, sum(_stream_pages(count, org["page_bytes"]) for count, _, _ in busiest))
        utilization = size / stream_wire.bytes
    elif pattern != "stream":
        raise ValueError(f"unknown DRAM access pattern {pattern!r}")
    rated = level.bandwidth_bytes_per_s
    original_rated = (record["pin_rate_gbps"] * record["io_bits_per_instance"] * record["instances"]
                      * NANOSECONDS_PER_SECOND / BITS_PER_BYTE)
    if refresh_scale != 1:
        timings = dict(record["timings_ns"])
        field = "tRFC_all" if record["refresh_mode"] == "all_bank" else "tRFC_bank"
        timings[field] *= _positive("refresh duration scale", refresh_scale)
        record = {**record, "timings_ns": timings}
    terms = _pattern_constraints(record, pattern, dq_read_fraction, row_payload, bursts, banks_active,
                                 rated / original_rated)
    stripe_scale = installed_channels / active_channels
    if busiest:
        _finite_stream_constraints(record, terms, busiest, dq_read_fraction)
        busiest_bytes = sum(count for _, count, _ in busiest) * org["burst_bytes"]
        stripe_scale = installed_channels * busiest_bytes / stream_wire.bytes
    elif gather_geometry:
        active_channels, banks_active, busiest_bytes = _finite_gather_constraints(
            record, terms, gather_geometry, random_allocations, installed_channels, dq_read_fraction)
        stripe_scale = installed_channels * busiest_bytes / random_wire_bytes
    dq = terms["DQ burst"]
    column = terms["column cadence"]
    scheduler_limits = {
        "DQ burst": dq, "column cadence": column,
        "command bus": terms["command bus"], "activation spacing": terms["activation spacing"],
        "bank row cycle": terms["bank row cycle"],
    }
    base_binding = max(scheduler_limits, key=scheduler_limits.get)
    base = scheduler_limits[base_binding]
    active = max(base, max(dq, column) + terms["DQ turnaround"])
    refresh = active * terms["refresh_blocked_fraction"] / (1 - terms["refresh_blocked_fraction"])
    total = (active + refresh) * stripe_scale
    wire_rate = rated * (dq / total)
    effective = wire_rate * utilization
    binding = "DQ bus + turnaround" if active > base else base_binding
    if stripe_scale - 1 > 1e-12:
        binding = "finite channel stripe"
    return {
        "rated_bytes_per_s": rated, "effective_bytes_per_s": effective,
        "rated_per_instance_bytes_per_s": rated / record["instances"],
        "effective_per_instance_bytes_per_s": effective / record["instances"],
        "fraction_of_rated": effective / rated, "binding": binding,
        "wire_effective_bytes_per_s": wire_rate,
        "wire_fraction_of_rated": wire_rate / rated, "payload_fraction": utilization,
        "pattern": pattern, "read_fraction": read_fraction, "dq_read_fraction": dq_read_fraction,
        "row_payload_bytes": row_payload,
        "wire_read_bytes": stream_wire.read_bytes if stream_wire else random_wire_bytes,
        "wire_write_bytes": stream_wire.write_bytes if stream_wire else float(),
        "timings_ns": record["timings_ns"], "organization": org, "instances": record["instances"],
        "installed_pseudochannels": installed_channels, "active_pseudochannels": active_channels,
        "active_banks_per_pseudochannel": banks_active,
        "refresh_mode": record["refresh_mode"], "source": record["source"], "assumptions": record["assumptions"],
        "ns_per_burst": {**terms, "refresh": refresh, "total": total},
        "refresh_blocked_fraction": terms["refresh_blocked_fraction"],
        "loss_ns_per_burst": {
            **({base_binding: (base - dq) * stripe_scale} if base > dq else {}),
            "DQ turnaround": (active - base) * stripe_scale,
            "refresh": refresh * stripe_scale,
            "finite channel stripe": dq * (stripe_scale - 1),
        },
    }


def access_groups(level: Any, traffic):
    """Keep each stream allocation and aggregate gathers of the same row size."""
    allocations = []
    random: dict[float, list[GatherAllocation]] = {}
    for transfer in traffic:
        gathers = gather_read_allocations(level, transfer)
        for part in gathers:
            random.setdefault(part.row_bytes, []).append(part)
        read = _remaining_stream_read(transfer, gathers)
        if read or transfer.write_bytes:
            allocations.append(DirectionBytes(read, transfer.write_bytes))
    if allocations:
        reads = sum(part.read_bytes for part in allocations)
        yield ("stream", reads, sum(part.write_bytes for part in allocations), None, tuple(allocations), reads)
    for row, parts in sorted(random.items()):
        extents = tuple(part.wire_bytes for part in parts)
        yield ("random", sum(extents), 0.0, row, extents, sum(part.payload_bytes for part in parts))


def busiest_direction_bursts(level: Any, traffic, direction: str) -> int:
    """Directional completion wave count under the declared finite channel mapping."""
    stripe, burst, channels = _stream_geometry(level)
    allocations, scatters = [], []
    for pattern, _, _, row, parts, _ in access_groups(level, traffic):
        if pattern == "stream":
            allocations.extend(part.read_bytes if direction == "read" else part.write_bytes for part in parts)
        elif direction == "read":
            scatters.append((_gather_stripes(level, row), parts))
    streams = [_stream_channel_bytes(size, stripe, channels) for size in allocations if size]
    stripe_bursts = math.ceil(stripe / burst)
    if not scatters:
        # Independently addressed contiguous allocations use the same channel origin.
        return sum((common + bool(extra)) * stripe_bursts + math.ceil((0 if extra else tail) / burst)
                   for common, extra, tail in streams)
    loads = [sum((common + (channel < extra)) * stripe_bursts
                 + (math.ceil(tail / burst) if channel == extra else 0)
                 for common, extra, tail in streams) for channel in range(channels)]
    for geometry, extents in scatters:
        for channel, assignments in enumerate(_gather_channel_runs(geometry, extents, burst, channels)):
            loads[channel] += sum(bursts * repetitions for bursts, repetitions in assignments.items())
    return max(loads)


def dram_service_seconds(level: Any, traffic, *, effective_rated_bytes_per_s: float | None = None) -> float:
    """Price mixed stream service and scattered reads sharing a DRAM port in one kernel."""
    return dram_traffic_service(level, traffic, effective_rated_bytes_per_s=effective_rated_bytes_per_s)[0]


def dram_traffic_service(level: Any, traffic, *, effective_rated_bytes_per_s: float | None = None) -> tuple[float, float]:
    """Return service seconds and bytes carried by the physical DRAM data bus."""
    rated_ratio = (effective_rated_bytes_per_s or level.bandwidth_bytes_per_s) / level.bandwidth_bytes_per_s
    duration = 0.0
    wire_bytes = 0.0
    for pattern, reads, writes, row, allocations, _ in access_groups(level, traffic):
        total = reads + writes
        estimate = dram_bandwidth(level, pattern, row_bytes=row,
                                  stream_allocations=allocations if pattern == "stream" else None,
                                  random_allocations=allocations if pattern == "random" else None)
        rate = estimate["wire_effective_bytes_per_s" if pattern == "random" else "effective_bytes_per_s"]
        duration += total / (rate * rated_ratio)
        wire_bytes += estimate["wire_read_bytes"] + estimate["wire_write_bytes"]
    return duration, wire_bytes


def summarize_dram_service(hw: Any, kernels, scheduled_terms) -> dict:
    """Aggregate independently priced pattern bounds at the final kernel clocks."""
    from collections import defaultdict

    controller = _catalog()["controller"]
    refresh_step = controller["refresh_sensitivity_fraction"]
    mix_step = controller["read_mix_step"]
    summary = {}
    for level in hw.memory:
        if not level.dram_timing:
            continue
        reads = useful_reads = writes = charged = ideal = float()
        patterns: dict = {}
        loss: dict[str, float] = defaultdict(float)
        bindings: dict[str, float] = defaultdict(float)
        sensitivity: dict[str, float] = defaultdict(float)
        infeasible: dict[str, str] = {}
        for kernel, terms in zip(kernels, scheduled_terms):
            traffic = kernel.access.get(level.name)
            charged_time = terms.get(f"memory:{level.name}", float())
            if not traffic or not charged_time:
                continue
            groups = access_groups(level, traffic.values())
            evaluated = [
                (pattern, rd, wr, row, allocations, useful, dram_bandwidth(
                    level, pattern, read_fraction=rd / (rd + wr), row_bytes=row,
                    stream_allocations=allocations if pattern == "stream" else None,
                    random_allocations=allocations if pattern == "random" else None))
                for pattern, rd, wr, row, allocations, useful in groups
            ]
            def rate_key(pattern):
                return "wire_effective_bytes_per_s" if pattern == "random" else "effective_bytes_per_s"

            base_time = sum((rd + wr) / info[rate_key(pattern)]
                            for pattern, rd, wr, _, _, _, info in evaluated)
            if not base_time:
                continue
            scale = charged_time / base_time
            for pattern, rd, wr, row, allocations, useful, info in evaluated:
                size = rd + wr
                group_time = scale * size / info[rate_key(pattern)]
                reads += rd
                useful_reads += useful
                writes += wr
                charged += group_time
                payload = useful + wr
                ideal += scale * payload / info["rated_bytes_per_s"]
                bindings[info["binding"]] += group_time
                ns_total = info["ns_per_burst"]["total"]
                for name, ns in info["loss_ns_per_burst"].items():
                    loss[name] += group_time * ns / ns_total
                padding = info["wire_read_bytes"] + info["wire_write_bytes"] - payload
                if padding > 0:
                    loss["burst padding"] += scale * padding / info["rated_bytes_per_s"]
                label = ("random" if pattern == "random" else
                         "mixed_stream" if rd and wr else "stream_read" if rd else "stream_write")
                entry = patterns.setdefault(label, defaultdict(float))
                entry["read_bytes"] += rd
                entry["useful_read_bytes"] += useful
                entry["write_bytes"] += wr
                entry["charged_service_s"] += group_time
                entry["wire_read_bytes"] += info["wire_read_bytes"]
                entry["wire_write_bytes"] += info["wire_write_bytes"]
                entry["wire_bytes"] += info["wire_read_bytes"] + info["wire_write_bytes"]
                for name, refresh, mix in (
                    ("shorter_tRFC_service_s", 1 - refresh_step, rd / size),
                    ("longer_tRFC_service_s", 1 + refresh_step, rd / size),
                    ("lower_read_share_service_s", 1, max(0, rd / size - mix_step)),
                    ("higher_read_share_service_s", 1, min(1, rd / size + mix_step)),
                ):
                    if name in infeasible:
                        continue
                    perturbed = allocations
                    if pattern == "stream" and mix != rd / size:
                        if mix < rd / size:
                            fraction = (rd - size * mix) / rd
                            perturbed = tuple(DirectionBytes(part.read_bytes * (1 - fraction),
                                                             part.write_bytes + part.read_bytes * fraction)
                                              for part in allocations)
                        else:
                            fraction = (size * mix - rd) / wr
                            perturbed = tuple(DirectionBytes(part.read_bytes + part.write_bytes * fraction,
                                                             part.write_bytes * (1 - fraction))
                                              for part in allocations)
                    try:
                        changed = dram_bandwidth(level, pattern,
                                                 read_fraction=mix if pattern == "stream" else rd / size,
                                                 row_bytes=row, refresh_scale=refresh,
                                                 stream_allocations=perturbed if pattern == "stream" else None,
                                                 random_allocations=allocations if pattern == "random" else None)
                    except DRAMTimingError as exc:
                        infeasible[name] = str(exc)
                        continue
                    sensitivity[name] += scale * size / changed[rate_key(pattern)]
        meta = level.dram_timing
        rated = level.bandwidth_bytes_per_s
        for item in patterns.values():
            item["effective_bytes_per_s"] = (item["useful_read_bytes"] + item["write_bytes"]) / item["charged_service_s"]
            item["wire_effective_bytes_per_s"] = item["wire_bytes"] / item["charged_service_s"]
        wire_bytes = sum(item["wire_bytes"] for item in patterns.values())
        wire_reads = sum(item["wire_read_bytes"] for item in patterns.values())
        rate = (useful_reads + writes) / charged if charged else None
        summary[level.name] = {
            "read_bytes": reads, "useful_read_bytes": useful_reads, "write_bytes": writes,
            "wire_bytes": wire_bytes, "wire_read_bytes": wire_reads, "wire_write_bytes": wire_bytes - wire_reads,
            "wire_effective_bytes_per_s": wire_bytes / charged if charged else None,
            "charged_service_s": charged,
            "rated_service_s": ideal, "rated_bytes_per_s": rated, "effective_bytes_per_s": rate,
            "rated_per_instance_bytes_per_s": rated / meta["instances"],
            "effective_per_instance_bytes_per_s": rate / meta["instances"] if rate is not None else None,
            "binding": max(bindings, key=bindings.get) if bindings else "unused",
            "binding_seconds": dict(bindings), "loss_seconds": dict(loss),
            "patterns": {name: dict(item) for name, item in patterns.items()},
            "timings_ns": meta["timings_ns"], "organization": meta["organization"], "instances": meta["instances"],
            "source": meta["source"], "assumptions": meta["assumptions"], "refresh_mode": meta["refresh_mode"],
            "sensitivity": {"tRFC_relative_step": refresh_step, "stream_read_share_step": mix_step,
                            **sensitivity, **{name: None for name in infeasible},
                            "infeasibility_reasons": infeasible},
        }
    return summary
