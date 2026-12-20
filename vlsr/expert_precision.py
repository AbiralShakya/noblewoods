"""Deterministic mean bounds for sampled expert service."""

from fractions import Fraction
import math


def _down(value):
    return math.nextafter(value, 0.0)


def _up(value):
    return math.nextafter(value, math.inf) if value else 0.0


def _probability_floor(value):
    rounded = float(value)
    return _down(rounded) if rounded > value else rounded


class OutcomeCoverage:
    """Credit unique priced outcomes with probability mass the law can prove.

    Uncredited probability is charged between the all-outcome extrema. The
    intervals certify the mean conditional on the mapped residence and costs.
    """

    def __init__(self, law):
        self.joint = bool(law.joint_tokens)
        self.uniform = None
        self.probabilities = {}
        self.outcomes = {}
        if law.uniform_support:
            self.uniform = _probability_floor(Fraction(1, math.comb(len(law.uniform_support), law.top_k)))
        elif not law.weights:
            masses = {atom: Fraction(p) for atom, p in (law.joint_tokens or law.subsets)}
            total = sum(masses.values())
            self.probabilities = {atom: _probability_floor(p / total) for atom, p in masses.items()}

    def add(self, groups, seconds, energy):
        if groups in self.outcomes or (self.uniform is None and not self.probabilities):
            return
        atoms = groups if self.joint else (subset for group in groups for subset in group)
        probabilities = (self.uniform if self.uniform is not None else self.probabilities.get(atom, 0.0)
                         for atom in atoms)
        mass = next(probabilities)
        for probability in probabilities:
            mass = _down(mass * probability)
            if not mass:
                return
        if mass:
            self.outcomes[groups] = (mass, seconds, energy)

    def missed_mass_upper(self):
        return min(1.0, _up(1 - _down(math.fsum(item[0] for item in self.outcomes.values()))))

    def mean_interval(self, extrema, quantity):
        low, high = extrema
        if low == high:
            return low, high
        contribution_above_low = _down(math.fsum(
            _down(item[0] * _down(max(0.0, item[quantity] - low))) for item in self.outcomes.values()))
        contribution_below_high = _down(math.fsum(
            _down(item[0] * _down(max(0.0, high - item[quantity]))) for item in self.outcomes.values()))
        return (_down(low + contribution_above_low), _up(high - contribution_below_high))


def within_target(mean, standard_error, interval, relative):
    if interval is None:
        return False
    low, high = interval
    tolerance = relative * low
    return max(standard_error, mean - low, high - mean) <= tolerance
