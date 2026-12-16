"""Composed numerical checks of the circuit reference models."""

from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from noblewoods.vector_recipes import execute_recipe


def test_log_of_shifted_exponential_sum(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "physical" / "openroad" / "sim"))
    from vector_accuracy import check, log_inputs

    result = check("log_positive_sum", log_inputs(128))
    assert result["exceptional_cases"] == 1
    assert result["max_ulp"] <= result["limit_ulp"]


def test_softmax_and_categorical_selection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "physical" / "openroad" / "sim"))
    from sa_model import f32_bits_value, round_to_f32_bits
    from vector_model import SIGN, divider_result, lane_result

    logits = [round_to_f32_bits(Fraction(x)) for x in (2, 1, -180)]
    maximum = lane_result("max", logits[0], lane_result("max", *logits[1:], 0, 0), 0, 0)
    shifted = [lane_result("add", x, maximum ^ SIGN, 0, 0) for x in logits]
    masses = [execute_recipe("exp", lane_result, (value, 0, 0, 0)) for value in shifted]
    total = lane_result("add", masses[0], lane_result("add", *masses[1:], 0, 0), 0, 0)
    probabilities = [divider_result("div", mass, total, 0, 0) for mass in masses]
    with localcontext() as context:
        context.prec = 100
        exact = [Decimal(x).exp() for x in (0, -1, -182)]
        expected = [round_to_f32_bits(Fraction(value / sum(exact))) for value in exact]
    assert all(abs(actual - wanted) <= 2 for actual, wanted in zip(probabilities, expected))
    assert masses[2] == probabilities[2] == 0

    # Target the second leaf of a four-leaf tree. The third mass underflows
    # and the fourth leaf is padding.
    ids = (0x01000000, 0x01000001, 0x01000002, 0x7FFFFFFF)
    masses.append(0)
    uniform = round_to_f32_bits(Fraction(7, 8))
    target = lane_result("mul", uniform, total, 0, 0)
    left = lane_result("add", *masses[:2], 0, 0)
    take_right = lane_result("compare", left, target, 0, 0)
    assert take_right == 0
    select_second = lane_result("compare", masses[0], target, 0, 0)
    assert lane_result("select", select_second, ids[1], ids[0], 0) == ids[1]
    assert f32_bits_value(target) > f32_bits_value(masses[0])


def test_greedy_tie_and_padding_keep_integer_ids(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "physical" / "openroad" / "sim"))
    from vector_model import INF, ONE, SIGN, lane_result

    # Prefer the lower valid ID on an equal score. -infinity padding cannot win.
    left, right = 0x01000001, 0x01000002
    score_tie = lane_result("compare", ONE, ONE, 0, 0) == 0
    left_lower = lane_result("int_compare", left, right, 0, 0)
    prefer_left = lane_result("predicate", int(score_tie), left_lower, 0, 0)
    choice = lane_result("select", prefer_left, left, right, 0)
    assert choice == left
    pad_wins = lane_result("compare", ONE, SIGN | INF, 0, 0)
    assert lane_result("select", pad_wins, 0xFFFFFFFF, choice, 0) == left
