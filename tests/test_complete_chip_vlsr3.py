"""The best split as one chip file, its complete baseline, and the page made from their priced points (docs/results/the_chip.md)."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def chips(monkeypatch, tmp_path):
    from vlsr import array_corrections
    for folder in ("repro/fixed_area", "repro/the_chip"):
        monkeypatch.syspath_prepend(str(ROOT / folder))
    import complete_chip
    monkeypatch.setattr(array_corrections, "REQUESTS", array_corrections.REQUESTS)        # what sized() sets goes back
    monkeypatch.setattr(complete_chip.study, "CACHE", tmp_path)
    return complete_chip


def test_the_file_is_the_split_the_study_recommends(chips):
    ours, _ = chips.chip()
    study = chips.study.design(load=16, ports=512, shared=2, vector=20, array_feeding="laid_out", hbm_refresh_gap="counted_512k")
    ours["overrides"]["hardware.tiers.sram.size"] = "2048KiB"
    assert {**ours, "chip": None} == {**study, "chip": None}


def test_areas_and_what_does_not_fit(chips):
    held = chips.held()["areas"]
    now = chips.sizes(["A", "D, the file as it is", "D", "D + bus"])
    for name, row in now.items():
        assert row["used"] == pytest.approx(held[name]["used"]) and row["used"] <= 840, name
    assert now["D"]["used"] - now["D, the file as it is"]["used"] == pytest.approx(18.83, abs=0.01)      # 256 KiB more of buffer
    chips.sized(512)
    whole, _ = chips.chip(base=True, shared=16)
    assert "error" in chips.study.area(whole)                                                              # the baseline gives up 2 MiB for its own buffer and skew
    chips.sized(1024)
    assert "error" in chips.study.area(chips.chip(ratio=3)[0])                                             # and D something for a wider bus's


def test_a_stored_point_runs_again(chips):
    spec, kib = chips.chip()
    chips.sized(kib)
    now = chips.study.point(({**spec, "options": {"mapper": "analytic"}}, chips.QWEN4, "decode", 16))
    held = chips.held()["points"][chips.name_of("D, the file as it is", (chips.QWEN4, "decode", 16), "analytic")]
    assert now["step_s"] == pytest.approx(held["step_s"], rel=1e-9) and now["energy_j"] == pytest.approx(held["energy_j"], rel=1e-9)


def test_the_page_is_its_tables(chips):
    import chip_tables
    text = chip_tables.PAGE.read_text()
    for name, lines in chip_tables.blocks().items():
        found = re.search(rf"<!-- table:{name} -->\n(.*?)\n<!-- end -->", text, re.S)
        assert found and found[1].strip() == "\n".join(lines).strip(), name


def test_the_bus_stops_binding_where_the_page_says(chips):
    held, cell = chips.held(), (chips.QWEN4, "decode", 16)
    for mapper in chips.MAPPERS:
        rate = {n: (r := held["points"][chips.name_of(n, cell, mapper)])["tokens"] / r["step_s"] for n in (*chips.SWEEP, "D + bus")}
        assert rate["bus 6144"] / rate["bus 5120"] < 1.001 < 1.03 < rate["bus 5120"] / rate["bus 4608"]
        assert rate["D + bus"] == pytest.approx(rate["bus 5120"], rel=1e-3)                                # three times the clock on today's wires is as good as half as many wires again


def test_the_layouts_energy(chips):
    import layout_energy
    now, held = layout_energy.slices(), layout_energy.json.loads(layout_energy.HELD.read_text())
    for chip in "AD":
        each, tile = layout_energy.line(now[chip])
        assert each + tile / 16 == pytest.approx(now[chip]["mac_pj_16"]) and each + tile / 2 == pytest.approx(now[chip]["mac_pj_2"])
    assert now == {"label": now["label"], "source": now["source"], **{k: layout_energy.read(ROOT / now[k]["file"]) for k in ("A", "D", "A_narrow")}}      # and those are the slices' own results
    assert held["judged_with"] == now                                                                                        # the page rests on the figures in slices.json
    for mapper in chips.MAPPERS:
        cell = (chips.QWEN4, "decode", 16)
        a, d = (held["points"][chips.name_of(n, cell, mapper)] for n in "AD")
        for n, r in (("A", a), ("D", d)):
            assert r["energy_j"] == pytest.approx(chips.held()["points"][chips.name_of(n, cell, mapper)]["energy_j"])       # the same steps
        assert a["array_clock_pj"] == d["array_clock_pj"]                                                                    # the engine charges both arrays the same clock
        for account, ratio in layout_energy.ratios(a, d).items():
            assert held["verdicts"][f"qwen4_35b_a3b|decode|16|{mapper}"][account][0] == pytest.approx(ratio), account
        dearer = {**now, "D": {**now["D"], "mac_pj_16": now["D"]["mac_pj_16"] + 1, "mac_pj_2": now["D"]["mac_pj_2"] + 1}}
        added = layout_energy.added_j(a, d, dearer)["replaced"][1] - layout_energy.added_j(a, d)["replaced"][1]
        assert added == pytest.approx(1e-12 * d["int8_macs"])


def test_the_order_and_the_size_of_a_sides_error(chips):
    """What the page's first lines say: D over A at 16 users keeps its order at x1.04 and x1.10, at x1.22 in 92 of 100."""
    pairs = chips.held()["pairs"]
    speed = {n: pairs[f"D over A|qwen4_35b_a3b|decode|{n}|accelforge"]["speed"] for n in (1, 16, 64)}
    assert [chips.mark(speed[n]) for n in (1, 16, 64)] == ["a", "b", ""] and int(100 * speed[16][1][2]) == 92
    assert all(chips.mark(r["energy_same_traffic"]) in ("=", " same") for k, r in pairs.items() if k.startswith("D over A"))
    assert all(chips.mark(r["speed"]) == "=" for k, r in pairs.items() if k.startswith("D + bus over D|qwen4_35b_a3b|decode"))


def test_small_requests_leave_less_for_the_wider_bus(chips):
    small, large = chips.json.loads(chips.REQUESTS.read_text()), chips.held()
    for mapper in chips.MAPPERS:
        name = f"qwen4_35b_a3b|decode|16|{mapper}"
        assert large["pairs"][f"D + bus over D|{name}"]["speed"][0] > 1.16 and 1.07 < small["pairs"][f"D + bus over D|{name}"]["speed"][0] < 1.08
        assert small["points"][f"A|{name}"]["step_s"] == pytest.approx(large["points"][f"A|{name}"]["step_s"], rel=1e-3)
