"""Reduce phase-matched DRAM supply traces to charge and rail work."""

import argparse
import json
from collections.abc import Mapping
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{label}: expected a finite number")
    return value


def _integrate(trace, duration_s, rails, label):
    if not isinstance(trace, (list, tuple)) or len(trace) < 2:
        raise ValueError(f"{label}: expected at least two samples")
    charges = {name: [] for name in rails}
    previous_t = None
    for index, sample in enumerate(trace):
        if not isinstance(sample, Mapping):
            raise ValueError(f"{label}[{index}]: expected a sample mapping")
        t = _number(sample["time_s"], f"{label}[{index}].time_s")
        current = sample["draw_a"]
        if not isinstance(current, Mapping) or current.keys() != rails.keys():
            raise ValueError(f"{label}[{index}].draw_a: expected the exact declared rail set")
        current = {name: _number(amps, f"{label}[{index}].draw_a.{name}") for name, amps in current.items()}
        if previous_t is None:
            if t != 0:
                raise ValueError(f"{label}: expected the first sample at zero")
        elif t <= previous_t:
            raise ValueError(f"{label}: sample times must increase strictly")
        else:
            for name in rails:
                charges[name].append((t - previous_t) * (previous_a[name] + current[name]) / 2)
        previous_t, previous_a = t, current
    if previous_t != duration_s:
        raise ValueError(f"{label}: final sample must match duration_s")
    return {name: fsum(parts) for name, parts in charges.items()}


def characterize(capture):
    """Report signed rail charge at the capture boundary, for one measured phase.

    Positive current draws charge from a fixed supply. The active and reference
    windows can use different sample grids. Their physical setup and duration
    must match, with only the declared operation changed.
    """
    if not isinstance(capture, Mapping):
        raise ValueError("expected a capture mapping")
    rails = capture["rails_v"]
    if not isinstance(rails, Mapping) or not rails or any(
        not isinstance(name, str) or not name.strip() or _number(volts, f"rails_v.{name}") <= 0
        for name, volts in rails.items()
    ):
        raise ValueError("rails_v: declare positive fixed voltages for all captured rails")
    duration = _number(capture["duration_s"], "duration_s")
    temperature = _number(capture["temperature_c"], "temperature_c")
    if duration <= 0 or temperature <= -273.15:
        raise ValueError("expected positive duration and temperature above absolute zero")
    provenance = {}
    for field in ("source", "boundary", "reference_state", "stimulus"):
        value = capture[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field}: describe the physical capture")
        provenance[field] = value

    reference = _integrate(capture["reference"], duration, rails, "reference")
    receipt = {**provenance, "temperature_c": temperature, "duration_s": duration,
               "rails_v": dict(rails), "reference_charge_c": reference,
               "reference_mean_current_a": {name: coulombs / duration for name, coulombs in reference.items()},
               "reference_mean_power_w": fsum(rails[name] * reference[name] / duration for name in rails)}
    if "active" not in capture:
        if "unit" in capture or "count" in capture:
            raise ValueError("unit and count require an active trace")
        return receipt

    unit = capture["unit"]
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit: name the counted event, such as ACT, REFab or read DQ bits")
    count = capture["count"]
    if type(count) is not int or count <= 0:
        raise ValueError("count: expected a positive integer")
    active = _integrate(capture["active"], duration, rails, "active")
    incremental = {name: (active[name] - reference[name]) / count for name in rails}
    work = {name: rails[name] * incremental[name] for name in rails}
    return {**receipt, "unit": unit, "count": count, "active_charge_c": active,
            "incremental_charge_c_per_unit": incremental, "incremental_work_j_per_unit": work,
            "incremental_total_work_j_per_unit": fsum(work.values())}


def characterize_burst(capture):
    """Partition incremental open-row work at the internal column-path boundary."""
    direction = capture["direction"]
    if direction not in ("read", "write"):
        raise ValueError("direction: expected read or write")
    if capture["boundary"] != "device_internal_column_path":
        raise ValueError("boundary: meter device-internal column work before the attachment PHY")
    bursts = capture["bursts"]
    useful_bits = capture["useful_bits_per_burst"]
    transitions = capture["data_transitions"]
    if any(type(count) is not int or count <= 0 for count in (bursts, useful_bits)):
        raise ValueError("bursts and useful_bits_per_burst: expected positive integers")
    if type(transitions) is not int or not 0 <= transitions <= bursts * useful_bits:
        raise ValueError("data_transitions: expected a count from zero to the total useful bits")
    setup = {field: capture[field] for field in
             ("rails_v", "duration_s", "temperature_c", "source", "boundary", "reference_state", "stimulus")}
    peripheral = characterize({**setup, "reference": capture["held"], "active": capture["command_only"],
                               "unit": "column burst", "count": bursts})
    data = characterize({**setup, "reference": capture["command_only"], "active": capture["active"],
                         "unit": "useful DQ bit", "count": bursts * useful_bits})
    return {**setup, "direction": direction, "bursts": bursts, "useful_bits_per_burst": useful_bits,
            "data_transitions": transitions, "peripheral_per_burst": peripheral, "data_per_dq_bit": data}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="JSON capture of fixed-voltage rail traces")
    parser.add_argument("--burst", action="store_true", help="partition a three-trace read or write capture")
    args = parser.parse_args(argv)
    try:
        data = args.capture.read_bytes()
        reducer = characterize_burst if args.burst else characterize
        receipt = reducer(json.loads(data))
        print(json.dumps({**receipt, "capture_sha256": sha256(data).hexdigest()}, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
