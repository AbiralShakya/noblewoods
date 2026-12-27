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
SCREEN = json.loads((ROOT / "repro/fair_baseline/screen_faster.json").read_text())
FINALS = json.loads((ROOT / "repro/fair_baseline/finals_faster.json").read_text())["rows"]
PAGE = (ROOT / "docs/results/fair_baseline.md").read_text()


def test_the_headline_pair_differs_in_its_ports_alone():
    all_ = run.designs()
    plain, more = ({"load": 8, **all_[name][1]} for name in run.PAIR)
    assert more.pop("ports") == 2 * plain.pop("ports") and plain == more


def test_no_plain_chip_is_better_all_round_than_the_pairs_by_more_than_a_thousandth():
    top = {m: run.best(SCREEN["rows"], "rebalanced", m)[5] for m in run.MODELS}
    worst = lambda chip: min(max(r[5] for r in SCREEN["rows"] if r[5] and (r[0], r[2]) == (chip, m)) / top[m] for m in run.MODELS)
    assert worst(run.PAIR[0]) > worst(run.allround(SCREEN["rows"])["plain"]) - 0.001


def test_the_tables_are_the_stored_runs():
    for name, made in run.tables().items():
        assert made in PAGE, name
    assert all(f"**{x}**" in PAGE for x in ("1.16", "1.29", "1.44"))
