"""Hot-path fast paths must return exactly what the general paths return."""

from collections import namedtuple

import pytest

from vlsr import marginal_trace as mt
from vlsr.clock_domains import COMPONENT_PREFIX, bridge_component
from vlsr.memory_pricing import configuration_token


def _reference_key(value):
    """The isinstance chain exact_key used before its exact-type fast path."""
    if isinstance(value, mt.Number):
        return (mt.Number, repr(float(value)), _reference_key(value.numerator), _reference_key(value.denominator),
                frozenset(value.labels), value.opaque, _reference_key(value.rate), _reference_key(value.reciprocal))
    if isinstance(value, tuple):
        return (type(value), tuple(_reference_key(item) for item in value))
    if value is None or isinstance(value, (bool, int, str)):
        return (type(value), value)
    if isinstance(value, float):
        return (float, repr(value))
    if isinstance(value, frozenset):
        return (frozenset, frozenset(_reference_key(item) for item in value))
    raise TypeError


Pair = namedtuple("Pair", "a b")


@pytest.mark.parametrize("value", [
    0.0, -0.0, 1.5, float("inf"), 3, True, False, None, "x",
    (1, 2.0, -0.0, "a", None), Pair(1, 2.0), frozenset({1, "a"}),
    mt.Number(2.0, 1.0, 0.5, frozenset({"l"}), rate=3.0),
    (mt.Number(1.0), (0.0, (True,))),
])
def test_exact_key_matches_reference(value):
    assert mt.exact_key(value) == _reference_key(value)
    assert type(mt.exact_key(value)[0]) is type(_reference_key(value)[0])


def test_exact_key_long_tuple_matches_reference():
    value = tuple(float(i) for i in range(100))
    assert mt.exact_key(value) == _reference_key(value)


def test_exact_key_rejects_unsupported():
    with pytest.raises(TypeError):
        mt.exact_key([1])


@pytest.mark.parametrize("choose, builtin", [(mt.maximum, max), (mt.minimum, min)])
def test_untraced_extremes_match_builtins(choose, builtin):
    assert mt.active_trace() is None and not mt.tracing()
    assert choose(1.0, 3.0, 2.0) == builtin(1.0, 3.0, 2.0)
    assert choose([4, 1, 9]) == builtin([4, 1, 9])
    assert choose([], default=7) == 7
    assert choose([(1, "b"), (2, "a")], key=lambda row: row[1]) == builtin([(1, "b"), (2, "a")],
                                                                          key=lambda row: row[1])
    first, second = mt.Number(1.0, labels=frozenset({"a"})), mt.Number(1.0, labels=frozenset({"b"}))
    assert choose(first, second) is builtin(first, second)
    with pytest.raises(TypeError):
        choose()
    with pytest.raises(ValueError):
        choose([])


def test_traced_extremes_still_merge_labels():
    first, second = mt.Number(1.0, labels=frozenset({"a"})), mt.Number(1.0, labels=frozenset({"b"}))
    with mt.Trace(1.0, 1):
        assert mt.tracing()
        assert set(mt.maximum(first, second).labels) == {"a", "b"}


def test_configuration_token_tracks_identity_changes():
    cache = {}
    leaf = [1.0, 2.0]
    config = {"a": leaf, "b": {"c": 3}}
    owner = object()
    token = configuration_token(cache, owner, config)
    assert token is not None
    assert configuration_token(cache, owner, config) is token

    leaf.append(4.0)  # a list grows
    grown = configuration_token(cache, owner, config)
    assert grown is not token
    assert configuration_token(cache, owner, config) is grown

    config["b"]["c"] = object.__new__(object)  # an opaque value is rejected after a change
    assert configuration_token(cache, owner, config) is None

    other = {"x": [1], "y": [2, 3]}
    token = configuration_token(cache, owner, other)
    # Equal total length with shifted boundaries is still a change.
    other["x"].append(2)
    other["y"].pop()
    assert configuration_token(cache, owner, other) is not token

    swapped_owner = object()
    swapped = {"k": 1.0}
    token = configuration_token(cache, swapped_owner, swapped)
    swapped["k"] = 1.0 + 0.0 * len(cache)  # an equal but distinct float
    assert configuration_token(cache, swapped_owner, swapped) is not token


def test_bridge_component_memo_is_exact():
    assert bridge_component(("compute:a", "memory:b")) == COMPONENT_PREFIX + "compute:a ↔ memory:b"
    assert bridge_component(("compute:a", "memory:b")) == COMPONENT_PREFIX + "compute:a ↔ memory:b"
    assert bridge_component(("x", "y", "z")) == COMPONENT_PREFIX + "x ↔ y (z)"
    assert bridge_component(("x", "y", 1)) == COMPONENT_PREFIX + "x ↔ y (1)"
    assert bridge_component(("x", "y", 1.0)) == COMPONENT_PREFIX + "x ↔ y (1.0)"
    assert bridge_component(["x", "y"]) == COMPONENT_PREFIX + "x ↔ y"
