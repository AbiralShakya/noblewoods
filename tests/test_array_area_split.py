"""The split with the arrays at the slices' area, and why the stored cell is larger (docs/results/array_area.md)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def area(monkeypatch, tmp_path):
    from vlsr import array_corrections
    for folder in ("repro/fixed_area", "repro/array_area"):
        monkeypatch.syspath_prepend(str(ROOT / folder))
    import array_area_split
    monkeypatch.setattr(array_corrections, "REQUESTS", array_corrections.REQUESTS)
    monkeypatch.setattr(array_area_split, "CACHE", tmp_path)
    monkeypatch.setattr(array_area_split.study, "CACHE", tmp_path)
    return array_area_split


def test_an_array_from_the_slices(area):
    """By the slices' own page: a BF16 mesh of 18.7 (A) and 20.1 mm2 (D); an INT8 column costs what the routed slice's does."""
    for load, bf16 in ((8, 18.7), (16, 20.1)):
        assert area.slice_cells(64, 64, load)["bf16"] / area.UTIL / 1e6 == pytest.approx(bf16, abs=0.1)
    narrow = area.slice_cells(64, 8, 8)["int8"]
    assert narrow == pytest.approx(597_768, rel=1e-3)                            # a_wide30's standard cells, fill left out


def test_the_engine_moves_and_comes_back(area):
    d = {"load": 16, "ports": 512, "shared": 2, "vector": 20}
    area.set_buffer(d)
    before = area.study.area(area.chip(d))["used"]
    with area.arrays_at(1.0):
        now = area.study.area(area.chip(d))["used"]
        tall = dict(rows=128, load=16, ports=1024, local=4, vector=24, shared=2)
        fits = area.study.area(area.chip(tall))
    assert before == pytest.approx(825.7, abs=0.1) and now == pytest.approx(559.2, abs=0.3)
    assert "error" not in fits and fits["used"] == pytest.approx(828.5, abs=1.0)
    assert area.study.area(area.chip(d))["used"] == before
    assert "error" in area.study.area(area.chip(tall))                           # at the engine's own area it does not


def test_why_the_stored_cell_is_large():
    um2 = {line.split()[0]: float(line.split()[1]) for line in (ROOT / "repro/array_area/stored_cell.txt").read_text().splitlines()}
    kept, dissolved = um2["bf16_as_stored_hierarchy_kept"], um2["bf16_dissolved"]
    assert kept == pytest.approx(650_820 / 64, rel=0.07)                         # the stored block's cells, routed
    assert um2["part_24x24_and_add"] - um2["part_8x8_and_add"] > 0.8 * (kept - dissolved)
    assert dissolved < 0.65 * kept


def test_the_page_is_its_tables_and_says_what_they_say(area):
    import json
    import array_area_tables
    text = area.PAGE.read_text()
    for name, lines in array_area_tables.TABLES.exists() and json.loads(array_area_tables.TABLES.read_text()).items():
        found = re.search(rf"<!-- table:{name} -->\n(.*?)<!-- end -->", text, re.S)
        assert found and found[1].strip() == "\n".join(lines).strip(), name
    over = json.loads(area.PRICED.read_text())["over_D"]
    at = lambda name, users=16: over[f"{name}|1|qwen4_35b_a3b|{users}|int8|accelforge"]["speed"][0]
    assert at("8 of 128x64, 16 rows, lanes x3") == pytest.approx(1.22, abs=0.005) and at("8 of 128x64, 16 rows, lanes x3", 1) < 1
    assert at("20 of 64x64, old ports and lanes") < 0.75 < 1 < at("8 of 64x64, twice D's ports, lanes x5.5") < 1.1
