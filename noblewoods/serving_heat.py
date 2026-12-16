"""Conservative steady heat checks for live serving handoff visits."""

from collections import Counter, defaultdict
from math import fsum

from noblewoods.backends import chosen_backend
from noblewoods.backends.builtin import HotSpotThermal, place_power
from noblewoods.mappers.base import EvaluationError


class EndpointHeat:
    """Combine independent component maxima over the dispatched service.

    Each event is treated as a sustained interval at its modeled mean power.
    Compute profiles and endpoint legs may overlap in the bound, including
    wire work for other requests. Inter-chip thermal coupling is outside a
    module-local stack, even when the physical modules share a package.
    """

    def __init__(self, hw, options):
        self.hw = hw
        self.model = chosen_backend(hw, "thermal", options.get("backends"))
        self.base = defaultdict(Counter)
        self.events = defaultdict(Counter)
        self.unchecked = set()
        self.backend = HotSpotThermal() if self.model == "hotspot" else None

    @staticmethod
    def _maximum(target, values):
        for name, value in values.items():
            target[name] = max(target[name], value)

    def profile(self, chips, report):
        thermal = report.thermal_detail
        if self.backend:
            watts = thermal.get("power_on_stack_w")
        else:
            area = self.hw.package.area_mm2
            density = thermal.get("w_per_mm2")
            watts = {"die": density * area} if area is not None and area > 0 and density is not None else None
        if watts is None:
            self.unchecked.add("mapped call heat is unavailable")
            return
        for chip in chips:
            self._maximum(self.base[chip], watts)

    def event(self, chips, span, joules, label):
        if joules is None or (not span and any(joules.values())):
            self.unchecked.add(f"{label} heat or its occupied interval is unavailable")
            return
        if not span:
            return
        watts = {key: value / span for key, value in joules.items() if value}
        if self.backend:
            stack, _ = self.backend.stack(self.hw)
            try:
                watts, _ = place_power(self.hw, stack, watts)
            except EvaluationError as exc:
                self.unchecked.add(f"{label}: {exc}")
                return
        else:
            # The entire endpoint energy bounds its die share.
            watts = {"die": fsum(watts.values())}
        for chip in chips:
            self._maximum(self.events[chip, label], watts)

    def checks(self, pool):
        rows = {}
        for chip, base in self.base.items():
            added = sum((watts for (owner, _), watts in self.events.items() if owner == chip), Counter())
            total = base + added
            if self.backend:
                stack, _ = self.backend.stack(self.hw)
                watts = dict.fromkeys(stack.power_keys(), 0.0) | dict(total)
                row = self.backend.details_placed(self.hw, watts, {})
                margin = row["margin_c"]
            else:
                density = fsum(total.values()) / self.hw.package.area_mm2
                limit = self.hw.thermal.max_w_per_mm2
                margin = limit - density
                row = {"model": self.model, "w_per_mm2": density, "max_w_per_mm2": limit}
            if margin is not None and margin < 0:
                raise ValueError(f"schedule.simulation pool {pool}, chip {chip}: combined endpoint and call heat "
                                 "exceeds the declared thermal limit")
            rows[chip] = {**row, "call_power_upper_w": dict(base), "endpoint_power_upper_w": dict(added)}
        return rows
