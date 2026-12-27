"""docs/results/die_size.md shows the stored run, and its equation sorts every stored chip."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("die_size_report", ROOT / "repro/die_size/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
PAGE = (ROOT / "docs/results/die_size.md").read_text()
ROWS = report.rows("now")


@pytest.mark.parametrize("die", [210, 300, 400, 500, 600, 720, 840])
def test_the_page_shows_the_stored_run(die):
    line = next(x for x in PAGE.split("<!-- table:sizes -->")[1].splitlines() if x.startswith(f"| {die} |"))
    cells = [c.strip() for c in line.strip("|").split("|")][1:]
    for i, model in enumerate(report.MODELS):
        plain, split = (report.best(ROWS, model, way, die)["tokens_per_s"] for way in report.WAYS)
        assert cells[3 * i:3 * i + 3] == [f"{plain:.1f}, {plain / die:.2f}", f"{split:.1f}, {split / die:.2f}", f"{split / plain:.2f}"]


def test_the_equation_says_which_chips_wait_for_their_edge():
    seen = {True: 0, False: 0}
    for r in ROWS:
        if r.get("model") == "qwen4_35b_a3b" and "tokens_per_s" in r:
            waits = 1.25 * 64 * r.get("load", 8) * r["arrays"] > report.BUS * report.edge_mm(r)
            assert waits == (r["edge_share"] > 0.05), (r["die"], r["way"], r["arrays"])
            seen[waits] += 1
    assert min(seen.values()) > 5


def test_nothing_fits_at_100_and_the_edge_crossings():
    assert all(r["arrays"] == 0 for r in ROWS if r["die"] == 100)
    assert report.crossing(8, 73.6, 60) ** 2 == pytest.approx(842, abs=1)
    assert report.crossing(16, 81.3, 60) ** 2 == pytest.approx(331, abs=1)
    assert (report.takeover(8, 73.6, 60), report.takeover(16, 81.3, 60), report.takeover(16, 85.6, 60)) == (843, 575, 602)


def test_only_the_chips_priced_again_differ_from_the_first_run():
    for first, now in zip(report.rows(), ROWS):
        assert {k: first.get(k) for k in report.SHAPE} == {k: now.get(k) for k in report.SHAPE}


def test_yield_and_the_split_over_four_dies():
    assert report.negative_binomial_yield(840, 0.1, 2) == pytest.approx((1 + 0.42) ** -2)
    assert report.spare(831, 60, 9, 0.0) == pytest.approx(1, abs=1e-6)
    four = json.loads((ROOT / "repro/die_size/four.json").read_text())["qwen4_35b_a3b rebalanced"]["tokens_per_s"]
    one = report.best(ROWS, "qwen4_35b_a3b", "rebalanced", 840)["tokens_per_s"]
    assert f"{one:.1f} | {four:.1f} ({four / one - 1:+.0%})" in PAGE
