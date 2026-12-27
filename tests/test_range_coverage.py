"""repro/range_coverage: the share of measurements inside a range, and what the score reads."""
import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def score():
    spec = importlib.util.spec_from_file_location("range_coverage_score", ROOT / "repro/range_coverage/score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_interval_is_clopper_pearson(score):
    low, high = score.interval(0, 10)
    assert low == 0 and high == pytest.approx(1 - 0.05 ** 0.1)
    low, high = score.interval(10, 10)
    assert low == pytest.approx(0.05 ** 0.1) and high == 1


def test_a_range_with_no_width_holds_nothing(score):
    assert score.needs(1.0, [-0.1, 0.1]) == 0 and score.needs(math.exp(0.2), [-0.1, 0.1]) == pytest.approx(2)
    assert score.needs(1.1, [0.0, 0.0]) == math.inf


def test_ranges_are_those_of_compare(score):
    """A step that waits on one boundary: the closed form and the draws give the same range."""
    score.STEPS["one"] = {"step_s": 1.0, "columns": ["compute:x"], "kinds": {"compute:x": ["arrays", "a"]}, "table": [[1.0, 0.0]], "count": [1]}
    drawn, closed = score.alone("one"), score.by_factor("arrays", "machine")
    assert drawn == pytest.approx(closed, abs=0.03)
    drawn, _ = score.ratio_range([(1, "one")], [(1, "one")])
    assert drawn == pytest.approx([0, 0], abs=1e-12)
