"""repro/what_if: taking a term away does to a step what the page says, and the page's tables are the stored run."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro/what_if"))
import what_if as w  # noqa: E402

OPS = [{"time_s": 11.0, "terms_s": {"compute:mxu": 10.0, "link:logic_controller_to_bank": 6.0, "memory:hbm": 2.0, "hbm_refresh": 1.0}},
       {"time_s": 4.0, "terms_s": {"memory:local": 4.0, "compute:mxu": 1.0}}]


def test_nothing_free_changes_nothing():
    assert w.without(OPS, ("nothing",)) == pytest.approx(15.0)


def test_the_next_slowest_takes_over_and_refresh_goes_with_the_memory():
    assert w.without(OPS, ("compute:mxu",)) == pytest.approx(7.0 + 4.0)
    assert w.without(OPS, w.HBM) == pytest.approx(10.0 + 4.0)
    assert w.without(OPS, ("memory:local",)) == pytest.approx(11.0 + 1.0)


def test_the_page_shows_the_stored_run():
    page = (ROOT / "docs/results/what_if.md").read_text()
    stored = json.loads((ROOT / "repro/what_if/qwen4.json").read_text())["users"]["16"]
    rows = [[float(x) for x in re.findall(r"\d\.\d\d", line)] for line in page.split("## One and 64 users")[0].splitlines() if line.startswith("| ") and re.search(r"\| \**\d\.\d\d", line)]
    want = [[round(stored[c]["free"][name], 2) for c in w.CHIPS] for name, _ in w.FREE]
    assert rows == want
