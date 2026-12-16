"""Growing-context service sums over discrete decode calls."""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from math import floor

from noblewoods.marginal_trace import accurate_total as fsum


# Keep short requests exact. Longer requests add checks to the base sampling
# grid and split it at physical transitions.
EXACT_STEPS = 24
SEGMENTS = 7
CHECK_STEPS = 4
MAX_PROFILES = 48


def rotary_residence_contexts(shape, count, options, validate_sum):
    """Compile the coefficient slices needed by an exact decode observation."""
    if (options.get("mapper_options", {}).get("coverage") != "all"
        or count > EXACT_STEPS and not validate_sum):
        return ()
    return tuple(dict.fromkeys(shape.context(index) for index in range(count)))


@dataclass(frozen=True)
class DecodeShape:
    """Fixed-width decode of requests that can finish at different steps."""

    lengths: tuple[tuple[int, int], ...]
    first_output_in_prompt: bool = False

    @property
    def peak(self):
        return max((prompt + output - 1 for prompt, output in self.lengths
                    if output > int(self.first_output_in_prompt)), default=None)

    def runs(self, count):
        """Return half-open step intervals over which the active maximum grows by one per call."""
        first = int(self.first_output_in_prompt)
        bounds = sorted({0, count, *(output - first for _, output in self.lengths if first < output < count + first)})
        return [(lo, hi, max(prompt for prompt, output in self.lengths if output > lo + first) + first + lo)
                for lo, hi in zip(bounds, bounds[1:])]

    def context(self, index):
        emitted = index + int(self.first_output_in_prompt)
        return max(prompt + emitted for prompt, output in self.lengths if output > emitted)


@dataclass(frozen=True)
class ContextBoundaries:
    live_steps: set[int]
    rounded_steps: set[int]


def context_transitions(shape, count, workload, rules, stripe):
    """Return step boundaries implied by active rows, page geometry and rounded allocation."""
    from noblewoods.placement import PlacementRule, _layer

    policy = tuple(PlacementRule.from_dict(rule) for rule in rules)
    weights = workload.meta.get("weights", {})
    growth = workload.meta.get("kv_growth", {})
    aliases = workload.meta.get("placement_aliases", {})
    tensors = [tensor for tensor in workload.tensors().values() if tensor.cls == "kv_cache"]
    runs = shape.runs(count)
    transitions = {lo for lo, _, _ in runs if lo}
    strides = set()
    for tensor in tensors:
        logical = replace(tensor, name=aliases[tensor.name]) if tensor.name in aliases else tensor
        layer = _layer(logical.name, weights)
        rule = next((rule for rule in policy if not rule.selects_experts
                     and (rule.matches(tensor, layer) or rule.matches(logical, layer))), None)
        pages = rule.pages if rule else None
        geometry = growth.get(tensor.name, {})
        window = geometry.get("window")
        positions = geometry.get("positions_per_group", 1)
        group_bytes = geometry.get("bytes_per_group", tensor.bytes / workload.seq_len)
        if window is not None:
            for lo, hi, start in runs:
                step = lo + window + 1 - start
                if lo < step < hi:
                    transitions.add(step)
        if pages:
            strides.add((1, pages.page_tokens, 1, None))
            row_bytes = Fraction(group_bytes) / workload.batch
            boundary = pages.near_bytes // row_bytes
            for lo, hi, start in runs:
                step = lo + boundary + 1 - start
                if lo < step < hi:
                    transitions.add(step)
        else:
            if positions > 1:
                # A complete indexed group becomes visible at a multiple of
                # its width. The next position reserves another group.
                strides.update(((1, positions, 0, None), (1, positions, 1, None)))
            if stripe and group_bytes:
                strides.add((max(1, Fraction(stripe) / Fraction(group_bytes)), positions, 1, window))
    rounded = set()
    for stride, group, offset, window in strides:
        for lo, hi, start in runs:
            stop = start + hi - lo - 1
            if window is not None:
                stop = min(stop, window)
            first_group = (start - offset) // group
            last_group = (stop - offset) // group
            blocks = range(first_group // stride, last_group // stride + 1)
            for block in blocks:
                context = floor(block * stride) * group + offset
                if start < context <= stop:
                    rounded.add(lo + context - start)
    return ContextBoundaries(transitions, rounded - transitions)


def physical_regime(report):
    """Identify observed tier moves, feasibility and changes in mapper or clock policy."""
    addressed = {name for field in ("addressed_dram", "addressed_sram")
                 for name in report.provenance.get(field, {}).get("allocations", {})}
    resident = set()
    coefficients = Counter()
    for row in report.residency:
        if row.is_transient:
            continue
        if row.rotary_position_range is not None and row.tensor not in addressed:
            # Equal-size coefficient slices at the same physical home use
            # the same service even when their model positions differ.
            coefficients[row.level, row.fmt, row.bytes, row.region_bytes] += 1
        else:
            resident.add((row.tensor, row.level))
    return (frozenset(resident), frozenset(coefficients.items()),
            report.feasible, tuple(report.clock_limited_by),
            tuple((kernel.kind, kernel.bound_by, tuple(
                (plan.active_banks, plan.stationary_loads, plan.waves,
                 (plan.attention_schedule.algorithm, tuple(block.key_tiles for block in plan.attention_schedule.blocks))
                 if plan.attention_schedule else None)
                for plan in kernel.tile_plans.values())) for kernel in report.ops))


def validate_context_sum(requests, context):
    enabled = requests.get("validate_context_sum", False)
    if type(enabled) is not bool or (enabled and context != "growing"):
        raise ValueError("schedule.requests.validate_context_sum must be a boolean and needs context_policy growing")
    return enabled


def redact_missing_energy(trajectory):
    """Keep time validation when one or more call energy terms are unknown."""
    keys = ("exact_energy_j", "estimated_energy_j", "signed_energy_error_j")
    for check in trajectory.get("validation", ()):
        for key in keys:
            check.pop(key, None)
    if validation := trajectory.get("exact_sum_validation"):
        for entry in (validation, *validation["segments"]):
            entry.update(dict.fromkeys(keys))


def sum_error(exact, estimate):
    seconds, joules = exact
    estimated_s, estimated_j = estimate
    return {"exact_seconds": seconds, "exact_energy_j": joules,
            "estimated_seconds": estimated_s, "estimated_energy_j": estimated_j,
            "signed_seconds_error": estimated_s - seconds,
            "signed_energy_error_j": estimated_j - joules if joules is not None else None}


@dataclass
class DecodeTrajectory:
    samples: dict[int, tuple[float, float]]
    pieces: list[tuple[int, int]]
    count: int
    evidence: dict

    def total(self, *, start=0, stop=None):
        """Sum discrete samples and straight lines within physical regimes."""
        stop = self.count if stop is None else stop
        if start >= stop:
            return 0.0, 0.0
        terms = [[], []]
        for left, right in self.pieces:
            lo, hi = max(left, start), min(right + 1, stop)
            span = hi - lo
            if span <= 0:
                continue
            mean = (lo + hi - 1 - 2 * left) / (2 * (right - left)) if right != left else 0.0
            for values, a, b in zip(terms, self.samples[left], self.samples[right]):
                values.append(span * (a + (b - a) * mean))
        return tuple(fsum(values) for values in terms)


def decode_trajectory(count, measure, *, transitions=(), regime=None, validate_sum=False):
    """Split at declared transitions and localize additional changes observed in probes."""
    samples, observed, pieces, windows = {}, {}, [], []
    prefix = range(min(CHECK_STEPS, count)) if count > EXACT_STEPS else ()
    unresolved = []

    def observe(index):
        if index not in observed:
            observed[index] = measure(index)
        return observed[index]

    def probes(left, right):
        return {left, (left + right) // 2, right}

    def fit(left, right):
        samples[left], samples[right] = observe(left), observe(right)
        middle = (left + right) // 2
        if left < middle < right:
            observe(middle)
            checked = (left, middle, right, *(step for step in prefix if left < step < right))
            if regime and len({regime(i) for i in checked}) > 1:
                split_probes = probes(left, middle) | probes(middle + 1, right)
                if len(observed) + len(split_probes - observed.keys()) <= MAX_PROFILES:
                    # Reserve both children's probes before refining either one.
                    for index in sorted(split_probes):
                        observe(index)
                    fit(left, middle)
                    fit(middle + 1, right)
                    return
                unresolved.append((left, right + 1))
            windows.append((middle, middle + 1, "interior check", left, right + 1))
        pieces.append((left, right))

    declared = set(transitions)
    boundaries = sorted({0, count, *declared})

    def required_profiles(bounds):
        points = set(prefix)
        for lo, hi in zip(bounds, bounds[1:]):
            points.update(probes(lo, hi - 1))
        return points

    required = required_profiles(boundaries)
    dense = len(required) > MAX_PROFILES
    if dense and not validate_sum:
        raise ValueError(f"schedule.requests.context_policy growing needs {len(required)} profiles to split and "
                         f"check every known transition, above the {MAX_PROFILES}-profile estimate limit. "
                         "Set schedule.requests.validate_context_sum: true for exact service.")
    if count <= EXACT_STEPS or dense:
        for index in range(count):
            fit(index, index)
    else:
        for split in (i * count // SEGMENTS for i in range(1, SEGMENTS)):
            proposed = sorted({*boundaries, split})
            probes_needed = required_profiles(proposed)
            if len(probes_needed) <= MAX_PROFILES:
                boundaries, required = proposed, probes_needed
        for index in sorted(required):
            observe(index)
        for lo, hi in zip(boundaries, boundaries[1:]):
            fit(lo, hi - 1)
    exact = len(samples) == count
    evidence = {"method": "exact" if exact else "piecewise linear estimate",
                "fit_profiles": len(samples), "profile_count": len(observed), "decode_calls": count,
                "estimator_profile_limit": MAX_PROFILES}
    if dense:
        evidence["exact_reason"] = "Known transitions exceed the estimate profile limit."
    if declared:
        evidence["transition_steps"] = sorted(declared)
    trajectory = DecodeTrajectory(samples, pieces, count, evidence)
    if not exact:
        windows.insert(0, (0, min(CHECK_STEPS, count), "compiled trajectory prefix", 0, count))
        checks = []
        for start, stop, scope, left, right in windows:
            reference = tuple(fsum(values) for values in zip(*(observe(step) for step in range(start, stop))))
            checks.append({"scope": scope, "step_start": start, "step_stop": stop,
                           "piece_start": left, "piece_stop": right,
                           **sum_error(reference, trajectory.total(start=start, stop=stop))})
        evidence.update(profile_count=len(observed), validation=checks,
                        feasibility_status="unverified between profiles",
                        error_scope="Observed errors within pieces and on the prefix, with compiled reservations held fixed")
        if unresolved:
            evidence["estimator_transition_coverage"] = "partial"
        if unresolved:
            evidence["unresolved_regime_intervals"] = unresolved
    if validate_sum:
        all_steps = [observe(index) for index in range(count)]
        breaks = set(declared)
        if regime:
            breaks.update(index for index in range(1, count) if regime(index - 1) != regime(index))
        bounds = sorted({0, count, *breaks})

        def exact_sum(start, stop):
            return tuple(fsum(values) for values in zip(*all_steps[start:stop]))

        evidence["exact_sum_validation"] = {
            "profile_count": count,
            **sum_error(exact_sum(0, count), trajectory.total()),
            "segments": [{"step_start": lo, "step_stop": hi,
                          **sum_error(exact_sum(lo, hi), trajectory.total(start=lo, stop=hi))}
                         for lo, hi in zip(bounds, bounds[1:])],
        }
        evidence.pop("feasibility_status", None)
    evidence["evaluated_contexts"] = len(observed)
    return trajectory
