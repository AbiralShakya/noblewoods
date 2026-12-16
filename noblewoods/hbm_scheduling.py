"""Sustained HBM scheduler service from pinned timing-only command traces."""

from functools import lru_cache
from math import isclose

from noblewoods.presets import HW_DIR
from noblewoods.spec import load_yaml


@lru_cache
def profiles():
    return load_yaml(HW_DIR.parent / "fabric" / "hbm_scheduling.yaml")["profiles"]


def _organization_profiles(record):
    """Keep the same scheduler envelope across timing and pin-rate perturbations."""
    org = record["organization"]
    for row in profiles():
        if (record["technology"] == row["technology"]
                and record["refresh_mode"] == row["refresh_mode"]
                and org["banks_per_pseudochannel"] == row["banks_per_pseudochannel"]
                and org["bank_groups"] == row["bank_groups"]
                and org["burst_bytes"] == row["burst_bytes"]):
            yield row


def matching_profile(record):
    """Qualify a simulated operating point only when its inputs agree."""
    return _matching_point(record, _organization_profiles(record))


def _matching_point(record, candidates):
    for row in candidates:
        if (isclose(record["refresh_rate_multiplier"], row["refresh_rate_multiplier"])
                and isclose(record["pin_rate_gbps"], row["pin_rate_gbps"])
                and record["timings_ns"].keys() == row["device_timing_ns"].keys()
                and all(isclose(value, row["device_timing_ns"][name])
                        for name, value in record["timings_ns"].items())):
            return row
    return None


def _interpolate(points, x):
    if x <= points[0][0]:
        return points[0][1]
    for (left, low), (right, high) in zip(points, points[1:]):
        if x <= right:
            return low + (high - low) * (x - left) / (right - left)
    return points[-1][1]


def _fraction(profile, pattern, read_fraction, row_bytes):
    if pattern == "random":
        points = sorted((entry["pattern"]["row_bytes"], entry["bandwidth_fraction"])
                        for entry in profile["results"] if entry["pattern"]["kind"] == "gather")
        return _interpolate(points, row_bytes)
    else:
        points = sorted((entry["pattern"].get("read_fraction", float(True)), entry["bandwidth_fraction"])
                        for entry in profile["results"] if entry["pattern"]["kind"] != "gather")
        return _interpolate(points, read_fraction)


def service_bound(record, pattern, read_fraction, row_bytes):
    candidates = tuple(_organization_profiles(record))
    if not candidates:
        return None
    match = _matching_point(record, candidates)
    profile = match or candidates[0]
    fraction = min(_fraction(item, pattern, read_fraction, row_bytes) for item in candidates)
    return {"qualification": "conditional" if match else "unresolved", "pin_bandwidth_fraction": fraction,
            **({} if match else {"reason": "Timing or refresh settings differ from the simulated point. "
                                "The fixed organization envelope still caps the analytical rate."}),
            "refresh_manager": profile["refresh_manager"],
            "scheduler": profile["scheduler"], "scope": profile["commands"], "source": profile["source"]}
