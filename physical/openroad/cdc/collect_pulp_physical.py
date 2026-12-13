"""Collect samples from one timed, routed PULP FIFO lane and clock pair."""

from base64 import b64decode
from gzip import decompress
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from collect import power
from collect_async_fifo import digest, digests, matches, stream


PATHS = (
    "write_setup", "read_setup", "write_hold", "read_hold", "write_to_read",
    "read_to_write", "async_data", "async_write_pointer", "async_read_pointer",
)


def timing(path, bits, depth):
    text = path.read_text()
    if re.findall(r"^fifo_timing_failures (\d+)$", text, re.M) != ["0"]:
        raise ValueError(f"{path.name}: missing successful routed timing gate")
    observed = re.findall(r"^fifo_path (\w+) slack_ns (\S+) covered_launch_pins (\d+)$", text, re.M)
    if len(observed) != len(PATHS) or {name for name, _, _ in observed} != set(PATHS):
        raise ValueError(f"{path.name}: incomplete routed timing path classes")
    coverage = {"async_data": bits * depth, "async_write_pointer": depth.bit_length(),
                "async_read_pointer": depth.bit_length()}
    rows = {}
    for name, value, covered in observed:
        slack, count = float(value), int(covered)
        if not math.isfinite(slack) or slack < 0 or count != coverage.get(name, 0):
            raise ValueError(f"{path.name}: failed routed timing or launch-pin coverage for {name}")
        rows[name] = {"slack_ns": slack, "covered_launch_pins": count}
    worst = re.findall(r"^fifo_worst (max|min) slack_ns (\S+)$", text, re.M)
    if len(worst) != 2 or {kind for kind, _ in worst} != {"max", "min"}:
        raise ValueError(f"{path.name}: missing overall setup or hold slack")
    overall = {kind: float(value) for kind, value in worst}
    if any(not math.isfinite(value) or value < 0 for value in overall.values()):
        raise ValueError(f"{path.name}: negative or nonfinite overall slack")
    return {"paths": rows, "worst_slack_ns": overall}


def stream_samples(directory, write_ps, read_ps):
    rows = []
    for phase in (177, 701):
        ready = stream(directory / f"ready-{phase}.log", 1024)
        stalled = stream(directory / f"stall-{phase}.log", 1024)
        single = stream(directory / f"single-{phase}.log", 0)
        # The window starts at the first consume, which stalls can delay. Compare
        # final consume times from the first accepted write, while keeping the
        # steady-state window for rate and switching-energy accounting.
        ready_completion = ready["first_word_latency_ps"] + ready["window_ps"]
        stalled_completion = stalled["first_word_latency_ps"] + stalled["window_ps"]
        if not stalled["reader_stalled_cycles"] or stalled_completion < ready_completion:
            raise ValueError(f"phase {phase}: reader stalls were ineffective or accelerated completion")
        rows.append({"phase_ps": phase, "ready": ready, "stalled": stalled, "single": single,
                     "ready_fraction_of_slower_clock": max(write_ps, read_ps) / ready["ps_per_word"]})
    return rows


def power_sample(directory, label, words):
    sim = directory / f"sim-{label}.log"
    row = stream(sim, words)
    start = matches(sim.read_text(), r"^window_start_ps (\d+) accepted_at_start \d+ consumed_at_start \d+$", sim)
    row["window_start_ps"] = int(start[1])
    row.update(power(directory / f"power-{label}.log"))
    return row


def require_matched_power(idle, active):
    for field in ("identity", "window_start_ps", "window_ps", "vcd_annotated_pins",
                  "annotation_inventory_sha256", "clocks", "flop_clock_domains"):
        if idle[field] != active[field]:
            raise ValueError(f"Power samples have mismatched {field}")


def checked_power_activity(directory, label):
    path = directory / f"{label}-activity.json"
    recorded = json.loads(path.read_text())
    sample = power_sample(directory, label, 0 if label == "idle" else 1024)
    files = recorded["raw_sha256"]
    vcd_manifest = digests(directory / "activity.sha256")
    identity = recorded["identity"]
    encoded_instances = directory / f"{label}-instance-power.txt"
    instance_bytes = decompress(b64decode(encoded_instances.read_bytes().strip(), validate=True))
    if (recorded["sample"] != label or any(recorded[key] != value for key, value in sample.items())
            or files[f"{label}.vcd"] != vcd_manifest[f"{label}.vcd"]
            or identity["capture_id"] != (directory / "capture-id.txt").read_text().strip()
            or sha256(instance_bytes).hexdigest() != files[f"{label}-instances.json"]
            or any(digest(directory / name) != files[name]
                   for name in (f"sim-{label}.log", f"power-{label}.log", f"{label}-pin-evidence.txt",
                                encoded_instances.name))):
        raise ValueError(f"{path.name}: recorded power arm does not match its capture")
    route = directory if (directory / "checkpoint.sha256").is_file() else directory.parent
    for key, manifest in (("checkpoint_sha256", "checkpoint.sha256"),
                          ("activity_inputs_sha256", "activity-inputs.sha256")):
        if identity[key] != digest(route / manifest):
            raise ValueError(f"{path.name}: inconsistent {manifest}")
    if (recorded["consumed_reads"] != sample["words"]
            or recorded["accepted_writes"] + recorded["initial_occupancy"] != recorded["consumed_reads"]):
        raise ValueError(f"{path.name}: power window endpoint accounting does not close")
    return recorded


def power_samples(directory, bits, depth, write_ps, read_ps):
    idle = checked_power_activity(directory, "idle")
    identity = idle["identity"]
    if (identity["bits"], identity["storage_depth"], identity["write_period_ps"],
            identity["read_period_ps"]) != (bits, depth, write_ps, read_ps):
        raise ValueError("Power sample geometry or directed periods conflict with routed timing")
    rows = {"idle": idle}
    for label in ("busy", "full_toggle"):
        active = checked_power_activity(directory, label)
        require_matched_power(idle, active)
        energy = (active["dynamic_w"] - idle["dynamic_w"]) * active["window_ps"] / active["consumed_reads"]
        if not math.isfinite(energy) or energy <= 0:
            raise ValueError(f"{label}: nonpositive incremental energy ({energy:g} pJ/word)")
        rows[label] = {**active, "incremental_pj_per_word": energy}
    return rows


def main(directory, bits, depth, write_ps, read_ps, group):
    timing_log = directory / "timing.log"
    report = timing_log.read_text()
    period = matches(report, r"^fifo_period_ps (\d+) (\d+)$", timing_log)
    if tuple(map(int, period.groups())) != (write_ps, read_ps):
        raise ValueError(f"{timing_log.name}: wrong write/read clock periods")
    area = float(matches(report, r"Design area ([\d.]+) um\^2", timing_log)[1])
    if area <= 0:
        raise ValueError(f"{timing_log.name}: invalid routed cell area")
    result = {
        "scope": "One isolated Nangate45 typical-corner lane with detailed-route parasitics and zero-delay activity.",
        "bits": bits, "depth": depth, "sync_stages": 2, "cell_area_um2": area,
        "write_period_ps": write_ps, "read_period_ps": read_ps,
        "timing": timing(timing_log, bits, depth),
        "timing_sha256": digest(timing_log),
        "route_checkpoint_sha256": digests(directory / "checkpoint.sha256"),
        "route_inputs_sha256": digests(directory / "route-inputs.sha256"),
        "route_tools_sha256": digests(directory / "route-tools.sha256"),
        "activity_inputs_sha256": digests(directory / "activity-inputs.sha256"),
        "collector_sha256": digest(Path(__file__)),
    }
    if group == "streams":
        result["streams"] = stream_samples(directory, write_ps, read_ps)
    elif group == "power":
        result["power"] = power_samples(directory, bits, depth, write_ps, read_ps)
        result["vcd_sha256"] = digests(directory / "activity.sha256")
    else:
        raise ValueError(f"Unknown measurement group {group}")
    (directory / "measurement.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    work, bits, depth, writer, reader, sample_group = sys.argv[1:]
    main(Path(work), int(bits), int(depth), int(writer), int(reader), sample_group)
