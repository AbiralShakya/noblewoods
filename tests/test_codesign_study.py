"""The machine and the model together: the equation for all splits at once is the published spreadsheet, the families are what the page says, and the page says what its tables say (docs/studies/codesign.md)."""
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch, tmp_path):
    from vlsr import array_corrections
    for folder in ("repro/fixed_area", "repro/codesign"):
        monkeypatch.syspath_prepend(str(ROOT / folder))
    import codesign_study
    monkeypatch.setattr(array_corrections, "REQUESTS", array_corrections.REQUESTS)
    monkeypatch.setattr(codesign_study, "CACHE", tmp_path)
    monkeypatch.setattr(codesign_study.area, "CACHE", tmp_path)
    monkeypatch.setattr(codesign_study.study, "CACHE", tmp_path)
    return codesign_study


def test_the_families_have_equal_parameters(study):
    """Mixers within 4% of each other, whole models and active parameters within 2.1%. Dense feed-forward can match the experts' active parameters or their total, not both."""
    mix = [study.parameters(m, "experts") for m in study.MIXERS]
    assert max(x[2] for x in mix) / min(x[2] for x in mix) < 1.04 and max(x[1] for x in mix) / min(x[1] for x in mix) < 1.021
    experts, thin, full = (study.parameters("hybrid", f) for f in study.FORWARD)
    assert thin[1] == pytest.approx(experts[1], rel=0.01) and full[0] == pytest.approx(experts[0], rel=0.001)


def test_the_equation_for_all_splits_is_the_spreadsheet(study):
    machines = [d for d in study.MACHINES.values()]
    c, sheets = study.cells(machines), study.area._sheets()
    starts = json.loads((study.CACHE / "starts.json").read_text())
    for head in (("hybrid", "experts", "decode", 16, 4096), ("latent", "thin", "prefill", 1, 4096)):
        ops = study.operations(head)
        mine = study.seconds(c, ops, keys=False)
        for i, d in enumerate(machines):
            s = starts[f"{d['rows']}x{d['columns']}"]
            one = {**s, "arrays": d["arrays"], "load": d["load"], "local": 8 * d["ports"], "banks": s["banks"] * d["vector"] / 8, "bus": s["bus"] * d["ratio"] / 2, "hbm": s["hbm"] * d["stacks"] / 2, "buffer": study.buffer_kib(d) * 1024}
            assert mine[i] == pytest.approx(sum(n * sheets.fitted.total(one, [op])[0] for op, n in ops), rel=1e-12)


def test_every_machine_fits(study):
    for name, d in {**study.MACHINES, **study.PROMPT_MACHINES}.items():
        assert study.used(d, 1) <= 840, name


def test_the_page_is_its_tables():
    folder = ROOT / "repro/codesign"
    text = (ROOT / "docs/studies/codesign.md").read_text()
    for name, lines in json.loads((folder / "tables.json").read_text()).items():
        found = re.search(rf"<!-- table:{name} -->\n(.*?)<!-- end -->", text, re.S)
        assert found is None or found[1].strip() == "\n".join(lines).strip(), name


def test_what_the_page_says():
    """Its headline figures, from the stored points."""
    import sys
    sys.path.insert(0, str(ROOT / "repro/codesign"))
    import codesign_tables as t
    one, many = t.load("engine")["points"], t.load("scale_engine")["points"]
    head = lambda m, ctx: (m, "experts", "decode", 16, ctx)
    for m, ctx in (("grouped", 4096), ("hybrid", 4096), ("hybrid", 32768), ("recurrent", 4096)):
        assert t.ms(one, "balanced, wide arrays", head(m, ctx)) <= 1.01 * t.ranked(one, head(m, ctx))[0][0]
    away = lambda points, machine, m, ctx, pool=None: t.ms(points, machine, head(m, ctx)) / t.ranked(points, head(m, ctx), pool)[0][0] - 1
    assert away(one, "ports", "recurrent", 32768) < 0.10 < 0.35 < away(one, "lanes", "grouped", 32768)
    gap = lambda points, ctx, pool=None: t.ranked(points, head("grouped", ctx), pool)[0][0] / t.ranked(points, head("recurrent", ctx), pool)[0][0]
    for ctx in (4096, 32768):
        assert gap(many, ctx, t.RACK) > 1.2 * gap(one, ctx) > 1.2
        prices = [t.priced(head(m, ctx), x)[0] for m in ("grouped", "recurrent") for x in ("1", "10")]
        assert prices[0] >= prices[1] > prices[3] <= prices[2]                    # cheaper bandwidth never hurts, and the recurrent model stays the fastest
    most, least, count = t.pinned_moves()
    assert count > 100 and most < 1.05
