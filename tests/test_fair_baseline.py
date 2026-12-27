"""docs/results/fair_baseline.md shows the stored runs, and the pair in its headline differs in its ports alone."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro/fixed_area"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("fair_baseline_run", ROOT / "repro/fair_baseline/run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)
SCREEN = json.loads((ROOT / "repro/fair_baseline/screen.json").read_text())
FINALS = json.loads((ROOT / "repro/fair_baseline/finals.json").read_text())["rows"]
PAGE = (ROOT / "docs/results/fair_baseline.md").read_text()


def test_the_headline_pair_differs_in_its_ports_alone():
    pair, all_ = run.allround(SCREEN["rows"]), run.designs()
    plain, more = ({"load": 8, **all_[pair[f]][1]} for f in ("plain", "rebalanced"))
    assert more.pop("ports") == 2 * plain.pop("ports") and plain == more


def test_both_tables_are_the_stored_runs():
    pair = run.allround(SCREEN["rows"])
    fast = lambda chip, model, users, mapper: max(r[5] for r in FINALS if r[5] and [r[0], r[2], r[3], r[4]] == [chip, model, users, mapper])
    rows = [[float(x) for x in re.findall(r"[\d.]+", line.split("|", 2)[2])] for line in PAGE.split("table:pair")[1].split("<!-- end")[0].splitlines() if re.search(r"\| \d+ \|", line)]
    want = []
    for model in run.MODELS:
        for users in (1, 16, 64):
            (a, b), (c, d) = ([fast(pair[f], model, users, k) for f in ("plain", "rebalanced")] for k in (None, "analytic"))
            want.append([users, round(a, 1), round(b, 1), round(b / a, 2), round(d / c, 2)])
    assert rows == want
    for model in run.MODELS:
        a, b = (run.best(SCREEN["rows"], f, model)[5] for f in ("plain", "rebalanced"))
        assert f"{a:.1f}" in PAGE and f"{b:.1f}" in PAGE and f"**{b / a:.2f}**" in PAGE
