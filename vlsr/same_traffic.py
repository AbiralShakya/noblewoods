"""Energy when two designs serve the same traffic.

Energy per token of a busy chip counts a faster chip twice: it does its work, and the leakage and memory standby it no longer pays for look like a saving. They are one only if the
machine then has other work, or sleeps. When both chips get a batch every T seconds, the faster one waits, and waiting costs its idle power:

    E(T) = E(step) + P_idle (T - step),   T the slower step

P_idle is what the chip draws with its clocks stopped: leakage of the logic and standby and refresh of the memory. Logic that is switched off or memory in self-refresh would lower it,
and a rack that turns whole machines off recovers the busy figure. So the truth of a deployment lies between the two.
"""
from typing import Any, Mapping, Optional


def idle_w(by_component_w: Optional[Mapping[str, float]]) -> Optional[float]:
    """Watts with the clocks stopped, from a report's ``background``."""
    if not by_component_w:
        return None
    return sum(v for k, v in by_component_w.items() if k == "static" or k.startswith("static:"))


def ratio(before_j: float, before_s: float, before_idle_w: Optional[float], after_j: float, after_s: float, after_idle_w: Optional[float]) -> Optional[float]:
    """Joules after over before, for the same work every max(before_s, after_s) seconds."""
    if before_idle_w is None or after_idle_w is None or not before_j or not after_j:
        return None
    period = max(before_s, after_s)
    return (after_j + after_idle_w * (period - after_s)) / (before_j + before_idle_w * (period - before_s))
