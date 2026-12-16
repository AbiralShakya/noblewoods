"""Shared placed heat and dispatch accounting for serving schedules."""

from collections import defaultdict
from dataclasses import replace
from math import fsum, isclose, isfinite, ulp
from noblewoods.backends import hotspot as hs
from noblewoods.dram_temperature import uses_temperature_profile
from noblewoods.thermal import PackageThermal, assessment_budget
from noblewoods.thermal_leakage import POWER_ACCOUNTING_TOL


QUALIFIED = "within modeled junction limit"


def _close(left, right):
    return isclose(left, right, rel_tol=POWER_ACCOUNTING_TOL)


def _billed_standby(component):
    # The evaluator bills installed clock watts for the full call and
    # captures their physical placement under static:clock:*.
    return component == "static" or component.startswith(("static:", "clock:"))


def _dram_operating_record(level):
    return level.dram_timing or getattr(level, "dram_energy_timing", None)


def _temperature_priced(level):
    record = _dram_operating_record(level) or {}
    return uses_temperature_profile(level) or "minimum_c" in record.get("temperature", {})


def rank_heat(pool, chips, components):
    """Identify one certain physical destination for each per-chip charge."""
    return {((pool, chip, term),): joules for chip in chips for term, joules in components.items() if joules}


class _Assembly(PackageThermal):
    """Use the package qualification path with an already placed upper map."""

    def __init__(self, hardware, geometry, limits):
        thermal = replace(hardware.thermal, tj_max_c=limits)
        super().__init__(replace(hardware, thermal=thermal, memory=[], meta={}))
        self.geometry = geometry

    def place(self, power, **_):
        keys = self.geometry[0].power_keys()
        if set(power) - set(keys) or any(not isfinite(w) or w < 0 for w in power.values()):
            raise hs.StackError("The serving assembly has an invalid placed power map.")
        return dict.fromkeys(keys, 0.0) | power, {}

    def qualify(self, power):
        self.budget = assessment_budget()
        return self._assess_package(power, 1, bound_leakage=True)


def _peak_load(duration, events):
    """Sum overlapping source watts before taking the spatial or electrical bound."""
    changes = defaultdict(list, {0.0: [], duration: []})
    for index, (start, stop, watts) in enumerate(events):
        if start < stop and watts:
            changes[start].append((index, watts))
            changes[stop].append((index, None))
    active = {}
    boundaries = sorted(changes)
    for start, stop in zip(boundaries, boundaries[1:]):
        for index, power in changes[start]:
            if power is not None:
                active[index] = power
            else:
                del active[index]
        terms = defaultdict(list)
        for power in active.values():
            for source, watts in power.items():
                terms[source].append(watts)
        yield stop - start, {source: fsum(watts) for source, watts in terms.items()}


class _Trace:
    def __init__(self, rate, duration, warmup):
        self.rate, self.duration, self.warmup = rate, duration, warmup
        self.events = []
        self.reasons = set()
        self.dispatched_j = []
        self.measured_j = []
        self.drained = False

    def visit(self, start, end, seconds, billed, measured, intervals):
        if billed == 0 and not intervals:
            return
        if billed is None or intervals is None:
            self.reasons.add("A dispatched visit has unavailable duration, energy or physical sources.")
            return
        amounts = []
        for offset, span, terms, *upper in intervals:
            # The ledger clips the nominal source interval. A shorter source
            # with an unknown start may draw its rated average anywhere in
            # the containing phase, so bound power over that whole phase.
            bound_span = upper[0] if upper else span
            local_end = offset + bound_span
            if (not isfinite(offset) or not isfinite(span) or not isfinite(bound_span)
                    or offset < 0 or span < 0 or bound_span < span
                    or local_end > seconds + 8 * ulp(seconds)
                    or any(not owners or not isfinite(j) or j < 0 for owners, j in terms.items())):
                self.reasons.add("A dispatched visit has an invalid heat interval or source.")
                return
            if not any(terms.values()):
                continue
            left = start + offset
            right = end if abs(local_end - seconds) <= 8 * ulp(seconds) else start + local_end
            if not span or left >= right:
                self.reasons.add("A powered visit has no resolved duration.")
                return
            stop = min(right, self.duration)
            self.events.append((left, stop, {key: j / span for key, j in terms.items() if j}))
            amounts.extend(terms.values())
            nominal_stop = stop if bound_span == span else min(stop, left + span)
            overlap = max(0.0, nominal_stop - max(left, self.warmup))
            self.measured_j.append(fsum(terms.values()) * min(1.0, overlap / span))
        actual = fsum(amounts)
        self.dispatched_j.append(actual)
        if not _close(actual, billed):
            self.reasons.add("Placed source energy and the dispatched service ledger disagree.")

    def finish(self, *, drained, service_j):
        self.drained = drained
        if not drained:
            self.reasons.add("The thermal interval ends with unfinished serving work.")
        self.service_j = service_j
