"""Compare real candidate plans at the same final schedule boundary."""

from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from itertools import islice

from noblewoods.mapping_control import MappingControlError
from noblewoods.mappers.base import CapacityError
from noblewoods.mappers.program_search import program_key, select_program
from noblewoods.physical_floor import MappingArithmeticFloor


_DEFAULT_TRIALS = 4


class CandidateUnavailable(MappingControlError):
    pass


def options_of(options):
    choice = options.get("schedule_search", "auto")
    if choice not in ("auto", "nominal", "final"):
        raise MappingControlError("options.mapper_options.schedule_search must be auto, nominal or final")
    for field in ("schedule_trials", "ffm_template_limit"):
        if field in options and (type(options[field]) is not int or options[field] < 1):
            raise MappingControlError(f"options.mapper_options.{field} must be a positive integer")
    return choice, options.get("schedule_trials")


def _signature(candidate):
    plan = getattr(candidate, "plan", candidate)
    return (tuple(sorted(plan.tile.items())), tuple(plan.loop_order),
            getattr(plan, "dataflow", None), getattr(plan, "array_slot", None), tuple(sorted(plan.reserved_bytes.items())),
            getattr(getattr(plan, "attention_schedule", None), "algorithm", None),
            getattr(plan, "sampling_exchange", None), tuple(sorted(getattr(plan, "grid", {}).items())),
            getattr(plan, "exchange_tier", None))


@dataclass
class Selection:
    forced: dict = field(default_factory=dict)
    choices: dict = field(default_factory=dict)
    executed: set = field(default_factory=set)
    selected: dict = field(default_factory=dict)
    arithmetic_floor: MappingArithmeticFloor = field(default_factory=MappingArithmeticFloor)

    def choose(self, name, candidates, cost):
        possible = {_signature(candidate): candidate for candidate in candidates}
        if name in self.forced:
            try:
                selected = possible[self.forced[name]]
                self.executed.add(name)
                self.selected[name] = self.forced[name]
                return selected
            except KeyError as exc:
                raise CandidateUnavailable(f"{name}: alternate mapping became physically unavailable") from exc
        priced = [(cost(candidate), _signature(candidate), candidate) for candidate in candidates]
        priced.sort(key=lambda item: item[0])
        baseline = priced[0]
        scored = [row for row in priced if isinstance(row[0], tuple) and len(row[0]) > 1]
        ranked = [baseline]
        if scored:
            # Consider a low-energy schedule before neighboring nominal tiles.
            ranked.extend(sorted(scored, key=lambda row: (row[0][1], row[0][0]))[:1])
        by_mode = {}
        for item in priced:
            by_mode.setdefault((item[1][2], item[1][5], item[1][6]), item)
        ranked.extend(by_mode.values())
        ranked.extend(priced)
        self.choices[name] = tuple(dict.fromkeys(signature for _, signature, _ in ranked))
        self.selected[name] = baseline[1]
        return baseline[2]


def _rank(report):
    return (report.feasible is not True, report.step_time_s, report.system_energy_j is None,
            report.system_energy_j or float())


def _alternatives(choices):
    """Enumerate by total shortlist distance from the local winners."""
    names = [name for name, candidates in choices.items() if len(candidates) > 1]
    frontier = [(1, ((index, 1),)) for index in range(len(names))]
    heapify(frontier)
    while frontier:
        distance, indices = heappop(frontier)
        yield {names[index]: choices[names[index]][rank] for index, rank in indices}
        index, rank = indices[-1]
        if rank + 1 < len(choices[names[index]]):
            heappush(frontier, (distance + 1, (*indices[:-1], (index, rank + 1))))
        for next_index in range(index + 1, len(names)):
            heappush(frontier, (distance + 1, (*indices, (next_index, 1))))


def _evidence(report, selection, overrides):
    arithmetic = selection.arithmetic_floor
    boundary_seconds = (report.physical_floor or {}).get("seconds")
    floor_s = max(arithmetic.seconds, boundary_seconds or float())
    operation, candidate = next(iter(overrides.items())) if len(overrides) == 1 else (None, None)
    return {"operation": operation, "candidate": candidate, "overrides": overrides, "feasible": report.feasible,
            "step_seconds": report.step_time_s, "step_energy_j": report.system_energy_j,
            "compute_floor_seconds": arithmetic.seconds,
            "physical_floor": {"seconds": floor_s, "arithmetic": arithmetic.resources,
                               "boundary_seconds": boundary_seconds},
            "occupancy_by_tier": {
                level.name: {"resident_bytes": level.used_bytes, "staging_bytes": level.reserved_staging_bytes,
                             "workspace_bytes": level.reserved_scratch_bytes}
                for level in report.levels
            }}


def evaluate_schedules(evaluator, hw, workload, options):
    _, limit = options_of(options.get("mapper_options") or {})
    # Bound repeated program evaluations independently of operation count.
    trials = limit or _DEFAULT_TRIALS
    def compare(probe_options):
        selection = Selection()
        base = evaluator(hw, workload, **probe_options(), _mapping_selection=selection)
        best = base
        winner, forced = selection, {}
        rows = [_evidence(base, selection, {})]
        for overrides in islice(_alternatives(selection.choices), trials):
            trial = Selection(forced=overrides)
            try:
                report = evaluator(hw, workload, **probe_options(), _mapping_selection=trial)
                if unexecuted := set(trial.forced) - trial.executed:
                    raise CandidateUnavailable(f"no selected plan for {', '.join(sorted(unexecuted))}")
            except (CapacityError, CandidateUnavailable) as exc:
                rows.append({"overrides": overrides, "feasible": False, "step_seconds": None,
                             "reason": str(exc)})
                continue
            rows.append(_evidence(report, trial, overrides))
            if _rank(report) < _rank(best):
                best, winner, forced = report, trial, overrides
        return winner.selected, (forced, rows), best

    key = program_key("mapping schedule", hw, workload)
    selected, (forced, rows) = select_program(
        key, options, compare,
        lambda chosen: evaluator(hw, workload, **options, _mapping_selection=Selection(forced=chosen)),
    )
    selected.provenance["mapping_search"] = {
        "policy": "bounded final schedule", "trial_budget": trials,
        "selected_overrides": forced, "evaluated": rows,
        "selection_order": ("feasibility", "step_seconds", "known step_energy_j", "step_energy_j", "trial order"),
    }
    return selected
