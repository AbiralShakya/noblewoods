"""The size of the error each side of a comparison gets, against the published changes it was sized on, and the network's against ring times it was not (docs/results/comparison_error.md)."""
import importlib.util
import sys
from pathlib import Path

import pytest

from vlsr import compare

HERE = Path(__file__).resolve().parents[1] / "repro/comparison_error"


def load(name):
    spec = importlib.util.spec_from_file_location(f"comparison_error_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(HERE))
    return module


@pytest.fixture(scope="module")
def side():
    return load("side_error")


@pytest.fixture(scope="module")
def rows(side):
    return list(side.points())


def test_the_file_holds_the_size_both_sets_ask_for(side, rows):
    assert side.size(rows) == compare.errors()["comparison"]["side"][0]["factor"]


def test_each_set_sizes_it_once_and_tests_it_once(side, rows):
    one, two = ([r for r in rows if r[0] == s] for s in (1, 2))
    assert (len(one), len(two)) == (18, 17)
    inside = lambda some, g: sum(side.held(r, g) for r in some)
    assert (side.size(one), inside(two, side.size(one))) == (1.61, 17)
    assert (side.size(two), inside(one, side.size(two))) == (1.23, 13)
    assert inside(rows, 1.0) == 10                                          # what vlsr compare did before


def test_ring_times_nobody_tuned_to_are_inside_the_networks_range():
    ring = load("ring_times")
    rows, now = list(ring.points()), compare._row("time", "network", {})["factor"]
    assert len(rows) == 50 and ring.inside(rows, now) == 50 and ring.inside(rows, 1.5) == 46
    assert max(r[3] for r in rows) < 1                                      # one-sided: the default latency is too slow everywhere
