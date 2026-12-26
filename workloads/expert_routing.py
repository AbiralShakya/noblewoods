"""Top-k expert routing laws and reproducible outcome integration."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import cached_property
from itertools import combinations, product
from functools import lru_cache
import math
import random
from typing import Mapping

FIELD = "workload.build.expert_routing"
PROBS = "workload.build.expert_probs"
# Numerical limits for enumeration and estimation, independent of model geometry.
EXACT_STATES = 2048
MASS_TOLERANCE = 1e-6


def layer_map(raw, field, *, legacy=False):
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field}: expected a mapping keyed by physical model layer")
    result = {}
    for key, item in raw.items():
        if type(key) is str and (legacy or (key.isascii() and key.isdecimal())):
            try:
                key = int(key)
            except ValueError:
                raise ValueError(f"{field}: layer ID {key!r} needs a nonnegative integer") from None
        if type(key) is not int or key < 0:
            raise ValueError(f"{field}: layer ID {key!r} needs a nonnegative integer")
        if key in result:
            raise ValueError(f"{field}: duplicate physical layer {key}")
        result[key] = item
    return result


def _number(value, field, *, maximum=math.inf):
    try:
        if type(value) in (int, float) and 0 <= value <= maximum and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{field}: expected a finite number in [0, {maximum:g}]")


def inclusion(raw, experts, top_k, field=PROBS):
    if not isinstance(raw, (list, tuple)) or len(raw) != experts:
        raise ValueError(f"{field}: expected {experts} inclusion probabilities")
    values = []
    for i, value in enumerate(raw):
        path = f"{field}[{i}]"
        try:
            probability = Decimal(value) if type(value) is str else value
            if type(value) not in (str, int, float) or not 0 <= probability <= 1:
                raise ValueError
            values.append(float(probability))
        except (InvalidOperation, ValueError):
            raise ValueError(f"{path}: expected a finite probability in [0, 1]") from None
    total = sum(values)
    if abs(total - top_k) > MASS_TOLERANCE * top_k:
        raise ValueError(f"{field}: inclusion probabilities must sum to top_k={top_k}")
    return tuple(values)


def peak_bounds(tokens, top_k, ranks, experts_per_rank, *, mean_by_rank=()):
    assignments = tokens * top_k
    # X_r <= min(k, E_r) per token. E[max X_r] <= sum E[X_r] and >= max E[X_r].
    upper = min(assignments, tokens * min(top_k, experts_per_rank))
    lower = max(math.ceil(assignments / ranks), max(mean_by_rank, default=0))
    return min(lower, upper), upper


def _entry(item, fields, path):
    if not isinstance(item, Mapping):
        raise ValueError(f"{path}: expected a mapping")
    if unknown := sorted(item.keys() - set(fields), key=str):
        raise ValueError(f"{path}.{unknown[0]}: unknown routing field")
    if missing := [name for name in fields if name not in item]:
        raise ValueError(f"{path}.{missing[0]}: required routing field")


def _subsets(raw, experts, top_k, field):
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{field}: expected a nonempty list of {{experts, frequency}} entries")
    result = {}
    for i, item in enumerate(raw):
        path = f"{field}[{i}]"
        _entry(item, ("experts", "frequency"), path)
        ids = _subset(item["experts"], experts, top_k, f"{path}.experts")
        if ids in result:
            raise ValueError(f"{path}: duplicate expert subset {ids}")
        result[ids] = _number(item["frequency"], f"{path}.frequency", maximum=1)
    return _distribution(result, field)


def _subset(ids, experts, top_k, field):
    if (not isinstance(ids, (list, tuple)) or len(ids) != top_k
            or any(type(e) is not int or not 0 <= e < experts for e in ids)
            or len(set(ids)) != top_k):
        raise ValueError(f"{field}: expected {top_k} distinct expert IDs in [0, {experts})")
    return tuple(sorted(ids))


def _distribution(result, field):
    total = math.fsum(result.values())
    if not math.isclose(total, 1, rel_tol=MASS_TOLERANCE):
        raise ValueError(f"{field}: frequencies must sum to 1 (got {total:g})")
    return tuple((key, value / total) for key, value in sorted(result.items()) if value)


def _joint_tokens(raw, experts, top_k, field):
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{field}: expected a nonempty list of {{tokens, frequency}} entries")
    result = {}
    size = None
    for i, item in enumerate(raw):
        path = f"{field}[{i}]"
        _entry(item, ("tokens", "frequency"), path)
        tokens = item["tokens"]
        if not isinstance(tokens, (tuple, list)) or not tokens or (size is not None and len(tokens) != size):
            raise ValueError(f"{path}.tokens: each measured outcome needs the same positive token count")
        size = len(tokens)
        key = tuple(_subset(ids, experts, top_k, f"{path}.tokens[{j}]") for j, ids in enumerate(tokens))
        if key in result:
            raise ValueError(f"{path}: duplicate joint token outcome")
        result[key] = _number(item["frequency"], f"{path}.frequency", maximum=1)
    return _distribution(result, field)


def _successive(weights, top_k):
    support = tuple(i for i, weight in enumerate(weights) if weight > 0)
    if top_k == len(support):
        return ((support, 1.0),)
    if math.comb(len(support), top_k) > EXACT_STATES:
        return ()
    # Equal-weight experts are exchangeable. Sum all draw orders by their
    # count from each weight class before expanding the final named subsets.
    by_weight = defaultdict(list)
    for expert in support:
        by_weight[weights[expert]].append(expert)
    classes = tuple(by_weight)
    sizes = tuple(len(by_weight[weight]) for weight in classes)
    states = {(0,) * len(classes): 1.0}
    prefixes = 0
    for _ in range(top_k):
        next_states = defaultdict(float)
        for selected, probability in states.items():
            remaining = tuple(size - n for size, n in zip(sizes, selected))
            scale = max(weight for weight, n in zip(classes, remaining) if n)
            rates = tuple(n * (weight / scale) for weight, n in zip(classes, remaining))
            mass = math.fsum(rates)
            for i, n in enumerate(remaining):
                if n:
                    updated = (*selected[:i], selected[i] + 1, *selected[i + 1:])
                    next_states[updated] += probability * (rates[i] / mass)
                    if prefixes + len(next_states) > EXACT_STATES:
                        return ()
        prefixes += len(next_states)
        states = next_states
    subsets = {}
    for selected, probability in states.items():
        count = math.prod(math.comb(size, n) for size, n in zip(sizes, selected))
        choices = (combinations(by_weight[weight], n) for weight, n in zip(classes, selected))
        for parts in product(*choices):
            subsets[tuple(sorted(e for part in parts for e in part))] = probability / count
    # Tiny positive weights can lose legal subsets to floating-point underflow.
    # Keep the weight-based sampler and envelope when the table loses support.
    return _distribution(subsets, FIELD) if all(subsets.values()) else ()


@dataclass(frozen=True)
class Law:
    name: str
    experts: int
    top_k: int
    subsets: tuple = ()
    weights: tuple = ()
    joint_tokens: tuple = ()
    data_field: str = FIELD

    @cached_property
    def support(self):
        if self.joint_tokens:
            return frozenset(e for tokens, _ in self.joint_tokens for subset in tokens for e in subset)
        if self.subsets:
            return frozenset(e for subset, _ in self.subsets for e in subset)
        if self.weights:
            return frozenset(i for i, w in enumerate(self.weights) if w)
        return frozenset(range(self.experts))

    @cached_property
    def uniform_support(self):
        if self.joint_tokens or (self.subsets and not self.weights):
            return ()
        positive = tuple(sorted(self.support))
        if not self.weights or len({self.weights[i] for i in positive}) == 1:
            return positive
        return ()

    def draw(self, rng):
        if self.uniform_support:
            return tuple(sorted(rng.sample(self.uniform_support, self.top_k)))
        if self.subsets:
            choices, mass = zip(*self.subsets)
            return rng.choices(choices, weights=mass)[0]
        # Exponential race implements successive sampling without a quotient that can overflow or underflow.
        ranked = []
        for expert, weight in enumerate(self.weights):
            if weight:
                wait = -math.log1p(-rng.random())
                ranked.append((math.log(wait) - math.log(weight) if wait else -math.inf, expert))
        return tuple(sorted(e for _, e in sorted(ranked)[:self.top_k]))

    def group(self, rng, tokens):
        if self.joint_tokens:
            choices, mass = zip(*self.joint_tokens)
            return rng.choices(choices, weights=mass)[0]
        return tuple(self.draw(rng) for _ in range(tokens))

    def exact(self, tokens, replicas):
        if self.joint_tokens:
            size = len(self.joint_tokens[0][0])
            if size != tokens:
                raise ValueError(f"{self.data_field}: measured token outcome contains {size} tokens, "
                                 f"but each EP group and microbatch routes {tokens}")
            groups = self.joint_tokens
            repeat = replicas
        else:
            subsets = self.subsets
            if self.uniform_support:
                size = math.comb(len(self.uniform_support), self.top_k)
                if size > EXACT_STATES:
                    return None
                subsets = tuple((ids, 1 / size) for ids in combinations(self.uniform_support, self.top_k))
            groups = subsets
            repeat = tokens * replicas
        if not groups or (len(groups) > 1 and
                          (repeat > EXACT_STATES.bit_length() or len(groups) ** repeat > EXACT_STATES)):
            return None
        if min(mass for _, mass in groups) ** repeat == 0:
            return None

        def enumerate_outcomes():
            for terms in product(groups, repeat=repeat):
                events, mass = zip(*terms)
                partition = events if self.joint_tokens else tuple(
                    events[i:i + tokens] for i in range(0, len(events), tokens))
                yield partition, math.prod(mass)

        return enumerate_outcomes()

    def marginals(self):
        if self.uniform_support:
            probability = self.top_k / len(self.uniform_support)
            return tuple(probability if expert in self.support else 0.0 for expert in range(self.experts))
        if self.top_k == 1 and self.weights:
            scale = max(self.weights)
            relative = tuple(w / scale for w in self.weights)
            mass = math.fsum(relative)
            probabilities = tuple(w / mass for w in relative)
            return probabilities if all(probabilities[e] for e in self.support) else None
        if not (self.subsets or self.joint_tokens):
            return None
        probabilities = [0.0] * self.experts
        if self.joint_tokens:
            for tokens, p in self.joint_tokens:
                for subset in tokens:
                    for e in subset:
                        probabilities[e] += p / len(tokens)
        elif self.subsets:
            for subset, p in self.subsets:
                for e in subset:
                    probabilities[e] += p
        if any(probabilities[e] == 0 for e in self.support):
            raise ValueError(f"{self.data_field}: positive inclusion probability is below the numeric range")
        return tuple(min(1.0, p) for p in probabilities)

    def occupancy(self, probabilities, tokens):
        if self.joint_tokens:
            result = [0.0] * self.experts
            for outcome, mass in self.joint_tokens:
                for e in set().union(*outcome):
                    result[e] += mass
            return tuple(result)
        return tuple(-math.expm1(tokens * math.log1p(-p)) if p < 1 else 1.0 for p in probabilities)


@dataclass(frozen=True)
class Routing:
    law: str
    layers: Mapping
    default: object = None
    seed: int = 0
    min_samples: int = 64
    max_samples: int = 1024
    relative_se: float = 0.01

    def for_layer(self, layer, experts, top_k):
        data = self.layers.get(layer, self.default)
        if data is None:
            return Law("uniform_subsets", experts, top_k)
        path = f"{FIELD}.layers.{layer}" if layer in self.layers else f"{FIELD}.default"
        if self.law == "weighted_without_replacement":
            if isinstance(data, Mapping):
                _entry(data, ("zipf_exponent",), path)
                exponent = _number(data["zipf_exponent"], f"{path}.zipf_exponent")
                weights = tuple(math.exp(-exponent * math.log(i + 1)) for i in range(experts))
                if any(w == 0 for w in weights):
                    raise ValueError(f"{path}.zipf_exponent: weights underflow, use a smaller exponent")
            else:
                if not isinstance(data, (list, tuple)) or len(data) != experts:
                    raise ValueError(f"{path}: expected {experts} successive draw weights")
                weights = tuple(_number(w, f"{path}[{e}]") for e, w in enumerate(data))
            if sum(w > 0 for w in weights) < top_k:
                raise ValueError(f"{path}: at least top_k={top_k} weights must be positive")
            equal = len({w for w in weights if w}) == 1
            return Law(self.law, experts, top_k, subsets=() if equal else _successive(weights, top_k),
                       weights=weights, data_field=path)
        if isinstance(data, Mapping):
            _entry(data, ("token_groups",), path)
            field = f"{path}.token_groups"
            return Law(self.law, experts, top_k, joint_tokens=_joint_tokens(
                data["token_groups"], experts, top_k, field), data_field=field)
        return Law(self.law, experts, top_k, subsets=_subsets(data, experts, top_k, path), data_field=path)


@dataclass(frozen=True)
class PlacementEstimate:
    inclusion: tuple
    occupancy: tuple
    inclusion_se: tuple
    occupancy_se: tuple
    distinct_se: float
    groups: int = 0
    inclusion_draws: int = 0
    converged: bool = True


def _bernoulli(counts, experts, trials):
    means = tuple(counts[e] / trials for e in range(experts))
    errors = tuple(math.sqrt(p * (1 - p) / (trials - 1)) for p in means)
    return means, errors


def placement_estimate(law, tokens, settings, seed):
    probs = law.marginals()
    if probs is not None:
        zeroes = (0.0,) * law.experts
        return PlacementEstimate(probs, law.occupancy(probs, tokens), zeroes, zeroes, 0.0)

    rng = random.Random(seed)
    inclusion, occupancy = Counter(), Counter()
    total = squares = 0
    groups = settings.max_samples
    for _ in range(groups):
        group = law.group(rng, tokens)
        touched = set().union(*group)
        inclusion.update(e for subset in group for e in subset)
        occupancy.update(touched)
        total += len(touched)
        squares += len(touched) ** 2
    draws = groups * tokens
    probs, inclusion_se = _bernoulli(inclusion, law.experts, draws)
    fetches, occupancy_se = _bernoulli(occupancy, law.experts, groups)
    distinct_se = math.sqrt((groups * squares - total ** 2) / (groups ** 2 * (groups - 1)))
    # An observed small error does not certify the probability of unsampled experts.
    return PlacementEstimate(probs, fetches, inclusion_se, occupancy_se, distinct_se, groups, draws, False)


def routing_options(raw):
    if raw is None or isinstance(raw, Routing):
        return raw
    keys = {"law", "layers", "default", "file", "seed", "min_samples", "max_samples", "relative_se"}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{FIELD}: expected a mapping with law, layers/default or file, and optional sampling settings")
    if unknown := sorted(raw.keys() - keys, key=str):
        raise ValueError(f"{FIELD}.{unknown[0]}: unknown routing field")
    law = raw.get("law")
    if law not in ("uniform_subsets", "weighted_without_replacement", "measured_subsets"):
        raise ValueError(f"{FIELD}.law: choose uniform_subsets, weighted_without_replacement or measured_subsets")
    if "file" in raw:
        raise ValueError(f"{FIELD}.file: supply a config-relative routing file through the configuration loader")
    if law == "uniform_subsets" and {"layers", "default"} & raw.keys():
        raise ValueError(f"{FIELD}: uniform_subsets does not take layer data")
    layers = layer_map(raw.get("layers", {}), f"{FIELD}.layers")
    if law != "uniform_subsets" and not layers and "default" not in raw:
        raise ValueError(f"{FIELD}: provide layers, default or file for {law}")
    for layer, distribution in layers.items():
        if distribution is None:
            raise ValueError(f"{FIELD}.layers.{layer}: omit the layer to use uniform routing or supply its distribution")
    if "default" in raw and raw["default"] is None:
        raise ValueError(f"{FIELD}.default: omit the default to use uniform routing or supply its distribution")
    seed = raw.get("seed", 0)
    minimum, maximum = raw.get("min_samples", 64), raw.get("max_samples", 1024)
    error = _number(raw.get("relative_se", 0.01), f"{FIELD}.relative_se", maximum=1)
    if type(seed) is not int or seed < 0:
        raise ValueError(f"{FIELD}.seed: expected a nonnegative integer")
    if type(minimum) is not int or type(maximum) is not int or not 2 <= minimum <= maximum:
        raise ValueError(f"{FIELD}: require 2 <= min_samples <= max_samples, both integers")
    if not error:
        raise ValueError(f"{FIELD}.relative_se: expected a positive relative standard error target")
    return Routing(law, layers, raw.get("default"), seed, minimum, maximum, error)


# ---------------------------------------------------------------- how many tokens each expert gets, on the marginal path

TOKENS = ("mean", "distribution", "busiest_rank")
TOKENS_FIELD = "workload.build.expert_tokens"
RANK_DRAWS = 200_000        # tokens drawn for the busiest rank, over all samples
RANK_SAMPLES = (64, 1024)   # and the fewest and the most samples


def token_histogram(probabilities, tokens):
    """Expected number of experts that get m tokens, for m = 1 .. ``tokens``. Tokens are independent, so an expert with inclusion
    probability q gets a binomial number: sum over experts of C(N, m) q^m (1 - q)^(N - m)."""
    tokens = int(round(tokens))
    found = [0.0] * (tokens + 1)
    for q, experts in Counter(probabilities).items():
        if q >= 1:
            found[tokens] += experts
        elif q > 0:
            log_q, log_rest, whole = math.log(q), math.log1p(-q), math.lgamma(tokens + 1)
            for m in range(tokens + 1):
                found[m] += experts * math.exp(whole - math.lgamma(m + 1) - math.lgamma(tokens - m + 1) + m * log_q + (tokens - m) * log_rest)
    return {m: count for m, count in enumerate(found) if m and count}


def whole_experts(histogram, experts, assignments):
    """A histogram of whole experts as close to ``histogram`` as whole experts allow: ``experts`` of them with ``assignments`` tokens together.

    Expert i of n gets the (i + 1/2) / n quantile. What the rounding leaves of the token count is then made up one token at a time, by
    the experts whose quantile is nearest to the step. Returns (tokens, experts) pairs, most tokens first."""
    total = math.fsum(histogram.values())
    n = min(max(int(round(experts)), 1), max(int(round(assignments)), 1))
    if not total or assignments <= 0:
        return []
    counts, below = sorted(histogram.items()), []
    seen = 0.0
    for m, count in counts:
        seen += count / total
        below.append((m, seen))
    rows, at = [], 0
    for i in range(n):
        while at < len(below) - 1 and below[at][1] < (i + 0.5) / n:
            at += 1
        rows.append(below[at][0])
    missing = int(round(assignments)) - sum(rows)
    while missing:
        up = missing > 0
        # The expert at the edge of its run moves: the last with m tokens to m + 1, or the first with m to m - 1. Each run's edge is off by this much.
        best = None
        for i in range(n):
            edge = (i == n - 1 or rows[i + 1] > rows[i]) if up else (rows[i] > 1 and (i == 0 or rows[i - 1] < rows[i]))
            if edge:
                share = next(s for m, s in below if m >= rows[i] - (0 if up else 1))
                off = abs(share - (i + (0 if up else 1)) / n)
                if best is None or off < best[0]:
                    best = off, i
        rows[best[1]] += 1 if up else -1
        missing += -1 if up else 1
        rows.sort()
    return sorted(Counter(rows).items(), reverse=True)


@lru_cache(maxsize=256)
def busiest_rank(probabilities, top_k, tokens, ranks, seed=0):
    """The rank with the most (token, expert) pairs, over seeded draws of ``tokens`` tokens on ``ranks`` equal ranges of experts.

    Uniform probabilities draw distinct top-k subsets. Other marginals leave the joint law open, and each expert's count is then drawn on
    its own. Returns the mean of the peak, its standard error, its 95% quantile and the mean number of tokens of the busiest rank's
    experts, most first."""
    import numpy as np

    experts, tokens = len(probabilities), int(round(tokens))
    rng, samples = np.random.default_rng(seed), max(RANK_SAMPLES[0], min(RANK_SAMPLES[1], RANK_DRAWS // max(tokens, 1)))
    uniform = len(set(probabilities)) == 1
    peaks, shapes = [], np.zeros(experts // ranks)
    for _ in range(samples):
        if uniform:
            chosen = rng.random((tokens, experts)).argpartition(top_k - 1, axis=1)[:, :top_k] if top_k < experts else np.tile(np.arange(experts), (tokens, 1))
            counts = np.bincount(chosen.ravel(), minlength=experts)
        else:
            counts = rng.binomial(tokens, probabilities)
        by_rank = counts.reshape(ranks, -1)
        load = by_rank.sum(axis=1)
        top = int(load.argmax())
        peaks.append(int(load[top]))
        shapes += np.sort(by_rank[top])[::-1]
    peaks = np.asarray(peaks, float)
    return {"assignments": float(peaks.mean()), "standard_error": float(peaks.std(ddof=1) / math.sqrt(samples)), "samples": samples,
            "q95": float(np.quantile(peaks, 0.95)), "tokens_by_expert": tuple(float(x) for x in shapes / samples),
            "law": "uniform_subsets" if uniform else "independent experts"}


def whole_rank(tokens_by_expert):
    """Mean token counts of a rank's experts as whole counts with the same total, largest remainder first."""
    rows = [math.floor(x) for x in tokens_by_expert]
    left = int(round(math.fsum(tokens_by_expert))) - sum(rows)
    for i in sorted(range(len(rows)), key=lambda i: rows[i] - tokens_by_expert[i])[:left]:
        rows[i] += 1
    return sorted(Counter(n for n in rows if n).items(), reverse=True)
