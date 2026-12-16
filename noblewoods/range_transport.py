"""Serving message hold, completion and energy at a common physical boundary."""

from collections import defaultdict
from dataclasses import dataclass

from noblewoods.evaluate import BITS_PER_BYTE, NS, PJ


@dataclass(frozen=True)
class MessageLeg:
    hold_s: float
    completion_s: float
    dynamic_j: float | None
    endpoint_w: dict
    trailing_gap_s: float = 0.0

    @property
    def seconds(self):
        return self.hold_s + self.completion_s


def message_hold_s(path, costs):
    return path.get("message_service_s", float()) + costs.get(("serving_hold", None), ("", 0.0))[1] * NS


def endpoint_standby_w(path, endpoint):
    return ((path.get("phy_idle_power_w") or 0.0)
            + path.get("range_costs", {}).get(("serving_standby", endpoint), ("", 0.0))[1])


def message_leg(path, payload, messages, *, message_sizes=None):
    """External channel occupation ends before propagation and completion."""
    from noblewoods.serving_transport import wire_occupancy

    costs = path.get("range_costs", {})

    def value(kind, endpoint=None):
        return costs.get((kind, endpoint), ("", 0.0))[1]

    if path.get("ethernet") and message_sizes is not None:
        wire = sum(wire_occupancy(path, size) for size in message_sizes)
        last_size = message_sizes[-1] if message_sizes else 0
    else:
        wire = wire_occupancy(path, payload)
        last_size = payload
    trailing_gap = (wire_occupancy(path, last_size) - wire_occupancy(path, last_size, drain=False)
                    if path.get("ethernet") else 0.0)
    hold = wire + messages * message_hold_s(path, costs)
    completion = messages * (path["latency_s"] + path.get("completion_delay_s", float())
                             + value("serving_completion") * NS)
    coefficient = path["energy_pj_per_bit"]
    energy = (None if payload and coefficient is None else
              (payload * BITS_PER_BYTE * (coefficient or float()) + messages * value("serving_event")) * PJ)
    endpoint = {pool: endpoint_standby_w(path, pool) for pool in path["endpoints"]}
    return MessageLeg(hold, completion - trailing_gap, energy, endpoint, trailing_gap)


def message_cost_records(path, leg, messages, calls):
    rows = {}
    for (kind, endpoint), (term, value) in path.get("range_costs", {}).items():
        is_static = kind == "serving_standby"
        count = 0 if is_static else messages * calls
        rows[term] = {"event_count": count,
                      "local_added_s": (count * value * NS
                                        if kind in ("serving_hold", "serving_completion")
                                        else 0.0),
                      "local_added_j": count * value * PJ if kind == "serving_event" else 0.0,
                      "installed_w": value if is_static else 0.0}
    if path.get("phy_idle_power_w") is not None:
        field = next((key for key, receipt in path.get("asserted", {}).items()
                      if receipt["field"] == "phy_idle_power_w"), None)
        if field is None:
            field = path.get("phy_idle_source_field")
        if field:
            for endpoint in leg.endpoint_w:
                rows[f"{field}.endpoints.{endpoint}"] = {
                    "event_count": 0, "local_added_s": 0.0, "local_added_j": 0.0,
                    "installed_w": path["phy_idle_power_w"],
                }
    return rows


def endpoint_cost_records(completions, calls):
    rows = defaultdict(lambda: {"event_count": int(), "local_added_s": float(), "local_added_j": float(), "installed_w": float()})
    for completion in completions:
        for event in completion.get("paths", ()):
            for stage in event["stages"]:
                if term := stage.get("range_cost"):
                    rows[term]["event_count"] += calls
                    rows[term]["local_added_s"] += stage["local_added_s"] * calls
                    if "already_priced_s" in stage:
                        rows[term]["already_priced_s"] = rows[term].get("already_priced_s", float()) + (
                            stage["already_priced_s"] * calls)
                    if "expected_events" in stage:
                        rows[term]["expected_events"] = rows[term].get("expected_events", float()) + (
                            stage["expected_events"] * calls)
    return rows


def require_copy_clock(report, paths, label):
    """The copy model has no operating clock across a stage's throttled interval."""
    if not report.clock_limited_by:
        return
    if any(path.read_credits or any(stage.range_cost for stage in (*path.command, *path.stages)) for path in paths):
        from noblewoods.fixed_plan import ReplayUnavailable

        raise ReplayUnavailable(f"{label}: characterized endpoint memory copy needs its operating clock "
                                f"under {', '.join(report.clock_limited_by)}")
