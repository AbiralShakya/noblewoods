"""The fixed-area study: the ports cost no area in the engine, the designs are the chips they are said to be, and the rule is the equation on the page."""
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parents[1] / "repro" / "fixed_area"


@pytest.fixture(scope="module")
def parts():
    sys.path.insert(0, str(HERE))
    try:
        yield __import__("study"), __import__("predict")
    finally:
        sys.path.remove(str(HERE))
        for name in ("study", "predict"):
            sys.modules.pop(name, None)


def test_the_base_is_the_published_chip(parts):
    study, _ = parts
    chip = yaml.safe_load((study.ROOT / "examples/chips/nw45_vlsr_realistic.yaml").read_text())
    assert {**study.design(), "chip": chip["chip"]} == chip


def test_ports_double_and_the_area_does_not_move(parts):
    study, _ = parts
    base, ports = study.area(study.design()), study.area(study.design(ports=512))
    assert (base["local_bytes_per_clock"], ports["local_bytes_per_clock"]) == pytest.approx((2048, 4096))
    assert ports["used"] == pytest.approx(base["used"]) and ports["used"] < study.DIE


def test_more_ports_than_macros_is_not_built(parts):
    study, _ = parts
    assert study.area(study.design(ports=1024))["local_bytes_per_clock"] == pytest.approx(4096)       # 2 MiB hold 512 macros


@pytest.mark.parametrize("design, dense, expert", [
    ({}, 32, 8), (dict(ports=512), 16, 8), (dict(rows=128, arrays=4, load=16), 16, 8), (dict(rows=128, arrays=4), 16, 16), (dict(ports=512, load=16), 16, 4)])
def test_the_table_of_clocks(parts, design, dense, expert):
    """The page's table, from the same scales the predictions use. A tile's clocks over its multipliers, against the base."""
    _, predict = parts
    rows, arrays = design.get("rows", 64), design.get("arrays", 8)
    size = rows * 64 * arrays / 32768                                   # multipliers against the base: a product has K N / (R C A) tiles an array
    for name, tokens, want in (("lm_head", 16, dense), ("experts.down.rest", 1, expert)):
        by = predict.scales(design, name, "decode", 16)
        array = by["compute:mxu"] * max(tokens, 8) * size
        sums = by["memory:local"] * 128 * tokens / 64 * size
        assert max(array, sums) == pytest.approx(want)


def test_a_mark_says_up_to_which_error_95_of_100_scenarios_keep_the_order(parts):
    """And equal numbers get no mark but the word same."""
    report = __import__("report")
    sys.modules.pop("report", None)
    made = lambda *shares: {"verdict": "depends", "sizes": [{"share_of_draws": s, "verdict": "clear" if s >= 0.95 else "tied"} for s in shares]}
    assert [report.mark(made(*x)) for x in ((0.99, 0.97, 0.95), (0.99, 0.95, 0.9), (0.96, 0.9, 0.7), (0.949, 0.8, 0.6))] == ["", "b", "a", "="]
    assert report.out_of_100(made(0.949, 0.8, 0.6)) == "94 | 80 | 60"
    assert report.mark({"verdict": "same", "sizes": []}) == " same"
