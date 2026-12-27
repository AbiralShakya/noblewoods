"""repro/closed_loop: a slower die stretches what is on it and nothing else, and the page's table is the stored run."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro/closed_loop"))
import loop  # noqa: E402

EXPERT = {"name": "experts.gate_up", "time_s": 11.0, "terms_s": {"compute:mxu": 10.0, "memory:hbm": 2.0, "hbm_refresh": 1.0}}
DENSE = {"name": "lm_head", "time_s": 4.0, "terms_s": {"memory:local": 4.0, "memory:hbm": 3.0}}


def test_the_die_stretches_and_the_memory_does_not():
    assert loop.stretched([DENSE], 2.0, 0.5) == (pytest.approx(8.0), [])
    assert loop.stretched([DENSE], 0.5, 0.0) == (pytest.approx(3.0), ["lm_head"])          # now memory binds: the plan would have to be made again


def test_stalls_take_the_place_of_the_engines_refresh():
    assert loop.stretched([EXPERT], 1.0, 0.0)[0] == pytest.approx(10.0)
    assert loop.stretched([EXPERT], 2.0, 0.1)[0] == pytest.approx(22.0)


def test_the_page_shows_the_stored_run():
    page = (ROOT / "docs/results/closed_loop.md").read_text().split("<!-- table:loop -->")[1].split("<!-- end -->")[0]
    rows = {(r["ns"], r["kib"], r["chip"]): r for r in json.loads((ROOT / "repro/closed_loop/loop.json").read_text())}
    ns, seen = None, 0
    for line in page.splitlines():
        cells = [c.strip(" *") for c in line.split("|")[1:-1]]
        if len(cells) != 5 or not cells[1].isdigit():
            continue
        ns = float(re.match(r"[\d.]+", cells[0])[0]) if cells[0] else ns
        b, d = (next(r for k, r in rows.items() if round(k[0], 2) == ns and k[1:] == (int(cells[1]), c)) for c in ("base", "D"))
        for cell, r in ((cells[2], b), (cells[3], d)):
            extra, speed = re.findall(r"[\d.]+", cell)
            assert (float(extra), float(speed)) == (round(100 * r["extra"], 1), round(r["tokens_per_s"], 1))
        assert float(cells[4]) == round(d["tokens_per_s"] / b["tokens_per_s"], 2)
        seen += 1
    assert seen == 10 and not any(r["memory_binds"] for r in rows.values())
