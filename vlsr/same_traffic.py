"""Energy when two designs serve the same traffic.

Energy per token of a busy chip counts a faster chip twice: it does its work, and the leakage and memory standby it no longer pays for look like a saving. They are one only if the
machine then has other work, or sleeps. When both chips get a batch every T seconds, the faster one waits, and waiting costs its idle power:

    E(T) = E(step) + P_idle (T - step),   T the slower step

P_idle is what the chip draws with its clocks stopped: leakage of the logic and standby and refresh of the memory. A chip whose arrays are switched off in the pauses of a step
(``logic.array_power_modes: race_to_idle``) has them off while it waits too: its P_idle is all the leakage less the arrays' share, not the mean over a step, in which they are on part of the time.
Until 27 December 2026 the mean was charged. The one wake at the end of a wait, under 0.01 mJ, is left out. Memory in self-refresh would lower P_idle further, and a rack that turns whole
machines off recovers the busy figure. So the truth of a deployment lies between the two.
"""
from typing import Any, Mapping, Optional


def idle_w(by_component_w: Optional[Mapping[str, float]]) -> Optional[float]:
    """Watts with the clocks stopped, from a report's ``background``."""
    if not by_component_w:
        return None
    return sum(v for k, v in by_component_w.items() if k == "static" or k.startswith("static:"))


def waiting_w(static_j: float, step_s: float, modes: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Watts of a chip that waits with its arrays switched off, or None for one that cannot switch them off. ``static_j`` is what the step paid, with the arrays off in its long pauses."""
    if not modes or "waiting_saves_w" not in modes or not step_s:
        return None
    return (static_j + modes["leak_saved_j"]) / step_s - modes["waiting_saves_w"]


def standing_j(energy: Mapping[str, float]) -> float:
    return sum(float(v) for k, v in energy.items() if k == "static" or k.startswith("static:"))


def of_result(report: Mapping[str, Any]) -> float:
    """The same from an engine result's own ``report``: joules a step by component, and the options it ran with."""
    static, step = standing_j(report["energy_by_component"]), float(report["step_time_s"])
    off = waiting_w(static, step, ((report.get("options") or {}).get("array_clock_gating") or {}).get("power_modes"))
    return static / step if off is None else off


def of_report(report: Mapping[str, Any]) -> Optional[float]:
    """Watts of the chip of a roofline report while it waits for its next batch."""
    background = report.get("background") or {}
    off = background.get("waiting_w")
    return idle_w(background.get("by_component_w")) if off is None else off


def ratio(before_j: float, before_s: float, before_idle_w: Optional[float], after_j: float, after_s: float, after_idle_w: Optional[float]) -> Optional[float]:
    """Joules after over before, for the same work every max(before_s, after_s) seconds."""
    if before_idle_w is None or after_idle_w is None or not before_j or not after_j:
        return None
    period = max(before_s, after_s)
    return (after_j + after_idle_w * (period - after_s)) / (before_j + before_idle_w * (period - before_s))
