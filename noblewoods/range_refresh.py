"""Expected entry delay for a periodic DRAM refresh schedule."""

from contextvars import ContextVar
from dataclasses import dataclass
from math import expm1, log1p, sqrt, ulp


refresh_horizons = ContextVar("refresh_horizons", default={})


@dataclass(frozen=True)
class RefreshEntry:
    domains: int
    interval_s: float
    duration_s: float
    horizon_s: float
    visits: int

    def timing(self, service_s):
        return entry_delay(self.domains, self.interval_s, self.duration_s, service_s, self.horizon_s, self.visits)

    def busy_budget(self, probability):
        return (residual_mean(self.domains, self.interval_s, self.duration_s) / self.visits
                + self.horizon_s * probability)

    def service_credit(self, service_s):
        allowance = service_s * self.duration_s / self.interval_s
        return (residual_mean(self.domains, self.interval_s, self.duration_s)
                - residual_mean(self.domains, self.interval_s, self.duration_s, allowance))


def refresh_period(record):
    timings = record["timings_ns"]
    duration = timings["tRFC_all" if record["refresh_mode"] == "all_bank" else "tRFC_bank"]
    # For per-bank refresh this is the revisit interval of the target bank.
    return timings["tREFI"] / record["refresh_rate_multiplier"], duration


def busy_probability(domains, fraction):
    return -expm1(domains * log1p(-fraction))


def residual_mean(domains, interval, duration, credit=float()):
    """Mean of (maximum remaining refresh time - credit) above zero."""
    span = max(0.0, duration - credit)
    if not domains or not span:
        return 0.0
    fraction = span / interval
    if domains == 1 or (domains + 1) * fraction < sqrt(ulp(1.0)):
        return span * fraction * domains / 2
    return span * (1 - busy_probability(domains + 1, fraction) / ((domains + 1) * fraction))


def entry_delay(domains, interval, duration, service, horizon, visits):
    """Return gross entry wait, overlap credit, and probability of finding refresh."""
    fraction = duration / interval
    probability = busy_probability(domains, fraction)
    priced = service * fraction
    gross = residual_mean(domains, interval, duration)
    excess = residual_mean(domains, interval, duration, priced)
    # The residual at entry can extend past the unretimed finish. Share
    # that initial opportunity across visits, then share the refresh time
    # during the call and deduct the sustained service already charged.
    new_busy = horizon * probability
    credit = min(gross - excess, gross / visits + new_busy)
    still_owed = min(excess, excess / visits + max(0.0, new_busy - priced))
    return credit + still_owed, credit, probability


def visit_horizons(report):
    """Equal shares of the optimistic call's elapsed time, by memory tier."""
    counts = {}
    for op in report.ops:
        visits = {(path.get("dependency_phase"), path["tier"])
                  for path in (op.memory_completion or {}).get("paths", ())}
        for _, tier in visits:
            counts[tier] = counts.get(tier, int()) + 1
    return {tier: (report.step_time_s / count, count) for tier, count in counts.items()}
