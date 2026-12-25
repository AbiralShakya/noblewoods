"""docs/results/a100_changes.md says what repro/a100_changes.py computes from the recorded runs."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a100_changes", ROOT / "repro" / "a100_changes.py")
changes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(changes)


def test_two_models_of_different_size_take_the_same_time():
    """Llama-3.2-1B over Qwen3-0.6B, forward, 1 x 2,048: 43.7 / 42.8 measured, 41.4 / 42.1 predicted, 1.83 by counting."""
    row = next(r for r in changes.training() if r["edit"] == "another model" and r["part"] == "forward")
    assert row["measured"] == pytest.approx(43.7 / 42.8) and row["vlsr"] == pytest.approx(41.4 / 42.1)
    assert row["count"] == pytest.approx(1.826, abs=0.001)


@pytest.mark.parametrize("rows, median, worst", [("train", 2.0, 7.2), ("held-out", 0.9, 10.7), ("calibration", 23.4, 95.5)])
def test_the_page_quotes_the_scores(rows, median, worst):
    got = changes.error(changes.training() if rows == "train" else changes.serving(rows))
    assert got == pytest.approx((median, worst), abs=0.05)
    page = (ROOT / "docs" / "results" / "a100_changes.md").read_text()
    assert f"VLSR: median {median}%, worst {worst}%" in page
