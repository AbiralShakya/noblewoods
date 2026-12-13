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

    @property
    def seconds(self):
        return self.hold_s + self.completion_s


def message_leg(path, payload, messages):
    """External channel occupation ends before propagation and completion."""
    from noblewoods.serving_transport import wire_occupancy

    costs = path.get("range_costs", {})

    def value(kind, endpoint=None):
        return costs.get((kind, endpoint), ("", 0.0))[1]

    hold = wire_occupancy(path, payload) + messages * value("serving_hold") * NS
    if "message_service_s" in path:
        hold += messages * path["message_service_s"]
    completion = messages * (path["latency_s"] + path.get("completion_delay_s", float())
                             + value("serving_completion") * NS)
    coefficient = path["energy_pj_per_bit"]
    energy = (None if payload and coefficient is None else
              (payload * BITS_PER_BYTE * (coefficient or float()) + messages * value("serving_event")) * PJ)
    endpoint = {pool: value("serving_standby", pool) for pool in path["endpoints"]}
    return MessageLeg(hold, completion, energy, endpoint)


def message_cost_records(path, leg, messages, calls):
    rows = {}
    for (kind, endpoint), (term, value) in path["range_costs"].items():
        is_static = kind == "serving_standby"
        count = 0 if is_static else messages * calls
        rows[term] = {"event_count": count,
                      "local_added_s": (count * value * NS
                                        if kind in ("serving_hold", "serving_completion")
                                        else 0.0),
                      "local_added_j": count * value * PJ if kind == "serving_event" else 0.0,
                      "installed_w": leg.endpoint_w[endpoint] if is_static else 0.0}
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
