"""Designer landmarks on a fixed-plan rate response."""

from dataclasses import dataclass
from math import nextafter


SLOPE_TOLERANCE = 0.10
NEAR_ZERO = 0.02


@dataclass(frozen=True)
class Sample:
    x: float
    branch: object
    through: float
    certified: bool = True

    def point(self, installed, view, x=None):
        x = self.x if x is None else x
        branch = self.branch
        seconds = branch.at(x - self.x)
        valid = seconds and branch.slope is not None and (branch.feasible or view == "fixed_clock")
        return {
            "rate": installed / x,
            "relative_reciprocal_rate": x,
            "reciprocal_interval": sorted((self.x, self.through)),
            "seconds": seconds,
            "tokens_per_s": branch.tokens / seconds if valid and branch.tokens is not None else None,
            "gain_percent": branch.slope * x / seconds if valid else None,
            "feasible": branch.feasible,
        }

    def crossing(self, target, edge=None):
        """Solve gain = x*T'(x)/T(x) on this affine piece."""
        b = self.branch.slope
        if not b or self.branch.seconds is None or target == 1:
            return None
        a = self.branch.seconds - b * self.x
        x = target * a / (b * (1 - target))
        if edge is None:
            edge = self.through
        return x if min(edge, self.x) < x < max(edge, self.x) else None

    def near(self, x, toward, installed, view):
        """Take a point just inside a piece for an independent replay."""
        offset = min(abs(x - toward) / 2, x * 1e-6)
        value = x + (offset if toward > x else -offset)
        if value == x and toward != x:
            value = nextafter(x, toward)
        return self.point(installed, view, value)


def dependency_change(before, after):
    def per_kernel(branch):
        return {(kernel, resource) for kernel, resources in branch.kernel_dependencies for resource in resources}

    prior, current = per_kernel(before), per_kernel(after)
    added = {resource for _, resource in current - prior}
    if not added:
        added = {name for name in set(after.binding) - set(before.binding) if not name.startswith("kernel:")}
    # A tie can resolve by dropping a dependency from the tight path.
    if not added and (prior - current or set(before.binding) - set(after.binding)):
        added = {name for name in after.binding if not name.startswith("kernel:")}
    return sorted(added)


def _threshold(samples, lower, upper, installed, view, *, entry=False):
    """Locate a threshold on certified pieces or bracket an observed crossing."""
    def inside(point):
        gain = point["gain_percent"]
        if gain is None:
            return None
        return lower <= gain <= upper

    edges = (lower, upper)
    expected = not entry
    previous = None
    covered = samples[0].x
    for sample in samples:
        point = sample.point(installed, view)
        state = inside(point)
        if state is None:
            previous = None
            continue
        if state != expected:
            if previous is None:
                if sample.x == samples[0].x:
                    return {"status": "exact", "rate": point["rate"], "point": point}
                continue
            prior, prior_point = previous
            if sample.certified and covered == sample.x and prior.through == sample.x:
                attained = {"status": "exact", "rate": point["rate"], "point": point,
                            "before": prior.near(sample.x, prior.x, installed, view),
                            "after": sample.near(sample.x, sample.through, installed, view)}
                return attained
            return {"status": "bracketed", "rate_interval": [prior_point["rate"], point["rate"]],
                    "before": prior_point, "after": point, "certified_through": installed / covered}
        edge = sample.point(installed, view, sample.through)
        edge_state = inside(edge)
        if edge_state is not None and edge_state != expected:
            candidates = [x for target in edges if (x := sample.crossing(target)) is not None]
            if candidates:
                x = max(candidates)
                point = sample.point(installed, view, x)
                event = {"status": "exact", "rate": point["rate"], "point": point,
                         "before": sample.near(x, sample.x, installed, view),
                         "after": sample.near(x, sample.through, installed, view)}
                if covered == sample.x:
                    return event
                return {**event, "certified_through": installed / covered,
                        "scope": "Exact crossing on a sampled piece. Earlier crossings are possible."}
        if covered == sample.x:
            covered = sample.through
        previous = sample, sample.near(sample.through, sample.x, installed, view)
    return {"status": "through" if covered == samples[-1].through else "sampled",
            "through_rate": installed / samples[-1].through, "certified_through": installed / covered}


def summarize(samples, installed, view, downward):
    """Extract engineering thresholds, separately from any first trace event."""
    start = samples[0].point(installed, view)
    gain = start["gain_percent"]
    if gain is None or gain == 0:
        return None
    tolerance = abs(gain) * SLOPE_TOLERANCE
    stable = _threshold(samples, gain - tolerance, gain + tolerance, installed, view)
    down_gain = downward.point(installed, view)["gain_percent"]
    lower = installed
    if down_gain is not None and abs(down_gain - gain) <= tolerance:
        candidates = [x for threshold in (gain - tolerance, gain + tolerance)
                      if (x := downward.crossing(threshold)) is not None]
        lower = installed / min(candidates, default=downward.through)
    saturation = _threshold(samples, -NEAR_ZERO, NEAR_ZERO, installed, view, entry=True)
    prior = samples[0]
    covered = prior.through
    binding = None
    for sample in samples[1:]:
        added = dependency_change(prior.branch, sample.branch)
        if added:
            adjacent = prior.through == sample.x and sample.certified
            binding = {"status": "exact" if adjacent and covered == sample.x else "bracketed",
                       "resources": added,
                       "rate_interval": [installed / max(sample.x, prior.through), installed / sample.x],
                       "certified_through": installed / covered,
                       "before": prior.near(max(sample.x, prior.through), prior.x, installed, view),
                       "after": sample.near(sample.x, sample.through, installed, view) if adjacent else
                       sample.point(installed, view)}
            break
        if covered == sample.x and sample.certified:
            covered = sample.through
        prior = sample
    if binding is None:
        binding = {"status": "through" if covered == samples[-1].through else "sampled",
                   "through_rate": installed / samples[-1].through, "resources": []}

    return {"slope_range": {"from_rate": lower, **stable} if stable else None,
            "saturation": saturation, "next_binding": binding}
