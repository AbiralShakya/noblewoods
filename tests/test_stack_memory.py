"""The "Memory hierarchy" and "SRAM, DRAM and HBM" steps against independent numbers: Ramulator 2.1, CACTI 7, ngspice and published papers."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from vlsr.stack.steps import cells, hierarchy
from vlsr.stack.steps._dram_schedule import limits, schedule
from vlsr.stack.steps._memory_data import RAMULATOR, READ_WAVE

ROOT = Path(__file__).resolve().parents[1]
POINTS = [(32, 64), (32, 128), (32, 256), (32, 512), (32, 1024), (8, 256), (8, 1024), (4, 1024), (1, 1024)]


def timing(name):
    sets = cells.timing_sets()
    t = dict(sets[name]["ns"])
    return {**t, "tCCD_S": sets["engine"]["jedec_tCCD_S"]} if name == "engine" else t


def ramulator(timing_set, pattern):
    return cells.ramulator_share("engine", timing_set, pattern)[0]


@pytest.mark.parametrize("name", ["engine", "folded"])
@pytest.mark.parametrize("banks,size", POINTS)
def test_schedule_agrees_with_ramulator(name, banks, size):
    assert schedule(timing(name), size, banks)["share"] == pytest.approx(ramulator(name, f"rr_{banks}_{size}"), rel=0.03)


@pytest.mark.parametrize("banks,size", POINTS)
def test_schedule_agrees_with_the_closed_form(banks, size):
    t = timing("engine")
    each = limits(t, size, banks)
    refresh = each.pop("refresh")
    assert schedule(t, size, banks)["share"] == pytest.approx((1 - refresh) * t["burst"] / max(each.values()), rel=0.04)       # the form has an endless queue


def test_schedule_keeps_the_timing_limits():
    t = timing("engine")
    out = schedule(t, 256, 32)
    acts = [(c * t["tCK"], b) for c, name, b, _ in out["commands"] if name == "ACT"]
    reads = [(c * t["tCK"], b) for c, name, b, _ in out["commands"] if name == "RD"]
    assert all(b[0] - a[0] >= t["tFAW"] for a, b in zip(acts, acts[4:]))
    assert all(b[0] - a[0] >= t["tRRD_S"] for a, b in zip(acts, acts[1:]))
    assert all(b[0] - a[0] >= (t["tCCD_L"] if a[1] % 8 == b[1] % 8 else t["tCCD_S"]) for a, b in zip(reads, reads[1:]))
    for bank in (0, 13, 31):
        own = [c * t["tCK"] for c, name, b, _ in out["commands"] if name == "ACT" and b == bank]
        assert all(b - a >= t["tRAS"] + t["tRP"] for a, b in zip(own, own[1:]))


def test_expert_reads_behave_like_a_stream_in_ramulator():
    for org, name in (("engine", "engine"), ("engine", "folded"), ("jedec12", "ramulator")):
        expert, stream = (cells.ramulator_share(org, name, p) for p in ("expert", "stream"))
        assert expert[0] / stream[0] > 0.99
        assert expert[1] < 0.045          # activates per 32-byte read: 1/32 is a full 1 KiB row, 1/8 is a new row every 256 bytes
    assert ramulator("engine", "expert") == pytest.approx(0.892, abs=0.005)


def test_browser_schedule_is_the_same_loop():
    node = shutil.which("node")
    if not node or subprocess.run([node, "--experimental-strip-types", "-e", ""], capture_output=True).returncode:
        pytest.skip("needs a node that runs TypeScript")
    t = timing("engine")
    code = f"import {{schedule}} from {json.dumps(str(ROOT / 'ui/src/stack/scenes/dram.ts'))}; console.log(JSON.stringify({json.dumps(POINTS)}.map(([b, z]) => schedule({json.dumps(t)}, z, b).share)))"
    done = subprocess.run([node, "--experimental-strip-types", "--input-type=module", "-e", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == pytest.approx([schedule(t, z, b)["share"] for b, z in POINTS], abs=1e-12)


def test_spice_read_agrees_with_the_cell_current():
    def when(col, volts):
        return next(r[0] for r in READ_WAVE if r[0] > 0.2 and r[col] <= volts)
    farads = 84.35e-6 * (when(2, 0.7) - when(2, 0.9)) * 1e-9 / 0.2
    wire = 131 * 0.11212e-15                               # data/openram/intra_macro, metal 2 per cell
    assert wire < farads < 5 * wire                         # the rest is the transistors' junctions
    assert farads == pytest.approx(51e-15, rel=0.05)
    macro = next(m for m in json.loads((ROOT / "data/openram/freepdk45.json").read_text())["macros"] if m["name"] == "freepdk45_w64_d512_b1_1rw")
    assert when(6, 0.5) - 0.25 < macro["best"]["clk_to_dout_ns"]["value"]       # word line to data is part of clock to data


def test_sram_figures_are_the_tables_and_cacti_disagrees_as_stated():
    d = cells.data()
    macro = next(m for m in json.loads((ROOT / "data/openram/freepdk45.json").read_text())["macros"] if m["name"] == "freepdk45_w64_d512_b1_1rw")
    assert d["macro"]["read_pj_per_bit"] == pytest.approx(macro["best"]["read_energy_pj"]["value"] / 64, rel=1e-3)
    assert d["macro"]["area_um2"] == pytest.approx(macro["best"]["area_mm2"]["value"] * 1e6, rel=1e-6)
    assert d["macro"]["area_um2"] / 1e6 / d["cacti"]["4096"]["area_mm2"] == pytest.approx(3.2, abs=0.1)
    assert d["macro"]["read_pj_per_bit"] / d["cacti"]["4096"]["read_pj_per_bit"] == pytest.approx(2.3, abs=0.1)
    assert d["cell"]["width_um"] * d["cell"]["height_um"] / 0.346 == pytest.approx(2.74, abs=0.02)


def test_hbm_energy_against_published_models():
    e = cells.data()["energy"]
    long_reads = e["read_pj_per_bit"] + e["row_pj"] / 8192 + e["attachment_pj_per_bit"]
    assert long_reads == pytest.approx(2.60, rel=0.20)      # AMD's Iso-HBM4 streams, ISCA 2025 Table 6
    standby = 1e12 * 2 * e["standby_w_per_stack"] / (4.096e12 * 8 * 0.94)
    four_reads = e["read_pj_per_bit"] + e["row_pj"] / 1024 + standby + e["attachment_pj_per_bit"]
    assert 0.70 < four_reads / 6.73 < 0.85                  # Ayna's HBM4 at 8 Gb/s with four reads per row: ours is lower


def test_every_published_figure_says_where_it_comes_from():
    for p in [*hierarchy.PUBLISHED, *(p for group in cells.PUBLISHED.values() for p in group)]:
        assert p["source"] and p["where"] and p["maker"] and 2000 < p["year"] <= 2026
    json.dumps([cells.data(), hierarchy.data()], allow_nan=False)
    assert len({tuple(r[:4]) for r in RAMULATOR}) == len(RAMULATOR)
