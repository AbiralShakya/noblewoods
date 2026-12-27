"""How the die divides in each number format: the equation, the area of a format's array, and that the engine comes back as it was (docs/results/split_by_format.md)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def split(monkeypatch, tmp_path):
    from vlsr import array_corrections
    for folder in ("repro/fixed_area", "repro/array_area", "repro/split_by_format"):
        monkeypatch.syspath_prepend(str(ROOT / folder))
    import format_split
    monkeypatch.setattr(array_corrections, "REQUESTS", array_corrections.REQUESTS)
    monkeypatch.setattr(format_split.study, "CACHE", tmp_path)
    return format_split


def test_what_gives_an_expert_its_weights(split):
    """The bus above 5.5 bits a weight, the wait for a sum below; in BF16 both within half a percent."""
    first = {f: min(l := split.limits(f, split.D), key=l.get) for f in split.FORMATS}
    assert first["INT8"] == first["FP8"] == "bus" and {first[f] for f in ("INT4 weights", "NVFP4", "MXFP4")} == {"wait"}
    bf16 = split.limits("BF16", split.D)
    assert bf16["wait"] == pytest.approx(bf16["bus"], rel=0.01) and bf16["wait"] == pytest.approx(8 * 1024 * 64 / (3 * 64 + 2))
    assert 8 * split.aas.BUS / split.limits("INT8", split.D)["wait"] == pytest.approx(5.47, abs=0.01)
    assert split.limits("INT4 weights", split.D)["wait"] / split.limits("INT8", split.D)["bus"] == pytest.approx(1.46, abs=0.01)


def test_the_area_of_a_formats_array(split):
    """INT8 is the slices' own array; 4-bit cells and their feet are smaller; a chip for BF16 leaves the INT8 mesh out."""
    mm2 = {f: split.array_mm2(f, split.D) for f in split.FORMATS}
    assert mm2["INT8"] == pytest.approx(split.aas.slice_mm2(64, 64, 16)) == mm2["BF16, both meshes"]
    assert mm2["MXFP4"] < mm2["NVFP4"] < mm2["INT4 weights"] < mm2["INT8"] < mm2["FP8"]
    assert mm2["BF16"] == pytest.approx(split.aas.slice_cells(64, 64, 16)["bf16"] / split.aas.UTIL / 1e6)


@pytest.mark.parametrize("fmt", ["INT8", "NVFP4", "BF16"])
def test_the_engine_takes_the_area_and_comes_back(split, fmt):
    d = split.D
    before = split.study.area(split.chip("INT8", d, split.QWEN3))["used"]
    with split.built(fmt, d, 1.0):
        now = split.study.area(split.chip(fmt, d, split.QWEN3))
    assert (now["mxu"] - split.aas.BUFFER * split.buffer_kib(fmt, d)) / 8 == pytest.approx(split.array_mm2(fmt, d), rel=1e-6)
    assert split.study.area(split.chip("INT8", d, split.QWEN3))["used"] == before


def test_the_page_holds_the_stored_tables(split):
    page = (ROOT / "docs/results/split_by_format.md").read_text()
    for name, lines in json.loads((ROOT / "repro/split_by_format/tables.json").read_text()).items():
        assert "\n".join(lines) in page, name


def test_the_controls(split):
    """Loading 32 rows and not 16 does nothing in INT8, whose bus is full, and helps where a weight has 4 bits."""
    over = json.loads((ROOT / "repro/split_by_format/priced.json").read_text())["points"]
    rate = lambda name, fmt, bits: over[split.label((name, fmt, split.QWEN4, 16, "accelforge", bits, 1))]["tokens_per_s"]
    wide, now = "8 of 128x64, 32 rows, lanes x2.5", split.INT8_BEST
    assert rate("D", "INT4 weights", "exact") > 1.1 * rate("D", "INT8", "exact") and rate("A", "INT4 weights", "exact") == pytest.approx(rate("A", "INT8", "exact"), rel=0.01)
    assert rate(wide, "INT4 weights", "exact") / rate(wide, "INT8", "exact") > rate(now, "INT4 weights", "exact") / rate(now, "INT8", "exact")
