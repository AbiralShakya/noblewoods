"""vlsr compare: a shared error cancels, each side's own never does, and the verdict follows the share of assumed scenarios."""
import math
import re
from statistics import NormalDist

import numpy as np
import pytest

from vlsr import compare


def design(name, hbm, mxu, *, built=("h", "m"), options=None, energy=1.0, own=True):
    """Two operations: one waits for HBM, one for the arrays."""
    table = np.array([[hbm, 0.1 * mxu, 0.0], [0.1 * hbm, mxu, 0.0]])
    return {"name": name, "chip": name, "batch": 1, "tokens": 1.0, "step_s": max(hbm, 0.1 * mxu) + max(0.1 * hbm, mxu), "energy_j": 2 * energy,
            "columns": ["memory:hbm", "compute:mxu"], "table": table, "count": np.array([1, 1]), "options": options or {}, "own_logic": own,
            "kinds": {"memory:hbm": ("dram", built[0]), "compute:mxu": ("arrays", built[1])},
            "energy": {"memory:hbm": (energy, "dram"), "static": (energy, "standby")}}


def shares(x):
    return [r["share_of_draws"] for r in x["sizes"]]


def test_the_same_design_gets_no_verdict():
    r = compare.judge(design("a", 1, 1), design("b", 1, 1))
    assert r["built_differently"] == []
    for key in ("speed", "energy"):
        assert r[key]["verdict"] == "same" and r[key]["better"] is None and r[key]["b_over_a"] == 1.0
        assert all(x["b_over_a_90"] == [1.0, 1.0] and x["share_of_draws"] is None and x["needs_gap"] == 0.0 for x in r[key]["sizes"])


def test_the_same_energy_gets_no_verdict_though_the_times_differ():
    r = compare.judge(design("a", 1, 1), design("b", 0.5, 0.5))
    assert r["energy"]["verdict"] == "same" and r["energy"]["better"] is None and r["speed"]["better"] == "b"


def test_a_gap_that_is_rounding_gets_no_verdict():
    a, b = design("a", 1, 1), design("b", 1, 1)
    b["step_s"] *= 1 + 4e-16
    assert compare.judge(a, b)["speed"]["verdict"] == "same"


def test_the_same_time_from_the_same_parts_has_no_range_when_only_energy_differs():
    r = compare.judge(design("a", 1, 1), design("b", 1, 1, energy=0.5))
    assert r["speed"]["verdict"] == "same" and r["speed"]["sizes"][-1]["b_over_a_90"] == [1.0, 1.0]
    assert r["energy"]["verdict"] == "clear" and r["energy"]["sizes"][-1]["b_over_a_90"][0] < 0.5 < r["energy"]["sizes"][-1]["b_over_a_90"][1]


def test_each_sides_own_error_never_cancels():
    """Everything 10% faster, built the same way: every boundary's error cancels and the order still turns round in some scenarios."""
    r = compare.judge(design("a", 1, 1), design("b", 1 / 1.1, 1 / 1.1))["speed"]
    assert [x["side"] for x in r["sizes"]] == [1.04, 1.10, 1.22]
    for x in r["sizes"]:
        spread = math.sqrt(2) * math.log(x["side"])
        assert x["needs_gap"] == pytest.approx(math.expm1(1.645 * spread), rel=0.05)
        assert x["share_of_draws"] == pytest.approx(NormalDist().cdf(math.log(1.1) / spread), abs=0.03)
    assert shares(r) == sorted(shares(r), reverse=True) and r["verdict"] == "depends"


def test_the_error_is_added_and_does_not_widen_the_others(monkeypatch):
    """Two spreads add as squares: a wide range hardly grows, a narrow one becomes the sides' own error."""
    a, wide, narrow = design("a", 1, 1), design("b", 1, 0.8, built=("h", "other")), design("b", 0.8, 0.8)
    now = {n: compare.judge(a, d)["speed"]["sizes"][-1]["needs_gap"] for n, d in (("wide", wide), ("narrow", narrow))}
    monkeypatch.setitem(compare.errors()["comparison"], "side_unbuilt", [{"factor": 1.0, "own": 1.0, "kind": "judgement", "source": "none"}])
    was = {n: compare.judge(a, d)["speed"]["sizes"][-1]["needs_gap"] for n, d in (("wide", wide), ("narrow", narrow))}
    side = math.expm1(1.645 * math.sqrt(2) * math.log(1.22))
    assert was["narrow"] == pytest.approx(0, abs=1e-9) and was["wide"] > 0.01
    for n in now:
        assert math.log1p(now[n]) == pytest.approx(math.hypot(math.log1p(was[n]), math.log1p(side)), rel=0.05)


def test_own_error_matters():
    small = compare.judge(design("a", 1, 1), design("b", 1, 0.97, built=("h", "other")))
    large = compare.judge(design("a", 1, 1), design("b", 1, 0.05, built=("h", "other")))
    assert small["speed"]["verdict"] == "tied" and large["speed"]["sizes"][0]["verdict"] == "clear"
    assert small["built_differently"] == ["compute:mxu"]


def test_machines_for_sale_get_the_measured_size_and_ours_get_several():
    bought = [design(n, x, x, built=("h", "m"), own=False) for n, x in (("a", 1), ("b", 0.8))]
    sizes = compare.judge(*bought)["speed"]["sizes"]
    assert len(sizes) == 1 and sizes[0]["side"] == compare.errors()["comparison"]["side"][0]["factor"] >= compare._row("time", "machine", {})["factor"]
    mixed = compare._sides(bought[0], design("c", 1, 1))
    assert [s["b"] for s in mixed] == [1.04, 1.10, 1.22] and {s["a"] for s in mixed} == {sizes[0]["side"]}


def test_one_design_alone_is_not_charged_for_a_comparison():
    r = compare.judge(design("a", 1, 1), design("b", 0.5, 0.5))
    assert 1.2 < r["speed_known_to"]["a"] < 1.6


def test_the_network_row_follows_the_latency():
    assert compare._row("time", "network", {})["factor"] == 2.4 and compare._row("time", "network", {"nvlink5_latency": "fitted"})["factor"] == 1.5


def test_options_pick_the_error_row():
    assert compare._row("time", "dram", {})["factor"] == 1.5
    assert compare._row("time", "dram", {"hbm_timing": "ramulator"})["factor"] < 1.3
    for table, kinds in compare.errors().items():
        for kind, rows in kinds.items():
            assert "needs" not in rows[-1], f"{table}.{kind} needs a last row that always fits"
            assert all(r["factor"] >= 1 and r["own"] >= 1 and r["kind"] in ("measured", "bracket", "judgement") and len(r["source"]) > 20 for r in rows)


def test_draws_repeat():
    a, b = design("a", 1, 1), design("b", 1, 0.8, built=("h", "o"))
    assert compare.judge(a, b) == compare.judge(a, b)


def test_verdicts():
    assert [compare._verdict(x) for x in (0.99, 0.95, 0.94, 0.8, 0.79)] == ["clear", "clear", "likely", "likely", "tied"]


def report(a, b):
    return compare.format_report({"model": "m", "phase": "decode", "context": 1, "draws": compare.DRAWS, "points": [compare.judge(a, b)], "corner": compare._row("time", "logic_corner", {}),
                                  "side": compare.errors()["comparison"], "own_logic": [a["own_logic"], b["own_logic"]]})


def test_report_shows_every_size_and_every_source():
    text = report(design("a", 1, 1), design("b", 0.5, 0.5, built=("h", "o")))
    assert "x1.04, x1.10, x1.22" in text and "memory:hbm" in text and "A100 matrix products" in text
    assert "No chip of ours has been measured" in text and "not the chance that a chip wins" in text
    assert "exactly the same number: no verdict" in text                     # the energies of the two are equal


def test_report_on_machines_for_sale_shows_one_size():
    text = report(design("a", 1, 1, own=False), design("b", 0.5, 0.5, own=False))
    assert "own of x1.29:" in text and "No chip of ours" not in text


def test_the_printed_share_never_rounds_up_to_a_verdict_it_missed():
    text = report(design("a", 1, 1), design("b", 0.7, 0.7))
    for share, word in re.findall(r"(\d+) (clear|likely|tied)", text):
        assert compare._verdict(int(share) / 100) == word


@pytest.mark.parametrize("chip", ["nw45_vlsr_realistic", "nw45_vlsr2"])
def test_a_design_against_itself_is_exactly_one(chip):
    """Whatever the model gets wrong, it gets wrong the same way twice."""
    from vlsr import bundled
    priced = compare.price((str(bundled.model("smollm2_135m")), str(bundled.chip(chip)), "decode", 4, 512))
    found = compare.judge(priced, priced)
    for key in ("speed", "energy", "energy_same_traffic"):
        assert found[key]["verdict"] == "same" and all(x["b_over_a_90"] == [1.0, 1.0] for x in found[key]["sizes"])


def test_the_same_traffic_charges_the_faster_chip_for_waiting():
    from vlsr.same_traffic import idle_w, ratio
    assert idle_w({"static": 30.0, "static:grid_loss:logic": 1.0, "clock:mxu": 8.0, "grid_loss:logic": 0.5}) == 31.0
    assert ratio(3.0, 0.050, 30.0, 2.5, 0.030, 30.0) == pytest.approx((2.5 + 30.0 * 0.020) / 3.0)          # finishing sooner saved 0.5 J, waiting costs 0.6
    assert ratio(3.0, 0.050, 30.0, 3.0 - 30.0 * 0.020, 0.030, 30.0) == pytest.approx(1.0)                  # a gain that saves standing power only saves nothing
    assert ratio(3.0, 0.050, None, 2.5, 0.030, 30.0) is None


def test_a_waiting_chip_has_its_arrays_off_if_it_can_switch_them_off():
    """A step of 50 ms with 34 W of leakage and standby, 6 W of it in arrays that were off for 20 ms and woke once for 3 uJ. While the chip waits they stay off."""
    from vlsr.same_traffic import of_report, waiting_w
    saved = 6.0 * (1 - 6e-4) * 0.020 - 3e-6
    modes = {"leak_saved_j": saved, "waiting_saves_w": 6.0 * (1 - 6e-4)}
    assert waiting_w(34.0 * 0.050 - saved, 0.050, modes) == pytest.approx(34.0 - 6.0 * (1 - 6e-4))
    assert waiting_w(34.0 * 0.050, 0.050, None) is None
    background = {"by_component_w": {"static": 31.6, "clock:mxu": 8.0}, "waiting_w": 28.0}
    assert of_report({"background": background}) == 28.0
    assert of_report({"background": {**background, "waiting_w": None}}) == 31.6


def test_compare_and_bundle_charge_a_waiting_chip_alike():
    """Two routes to the same watts: ``vlsr compare`` reads the engine's result, ``vlsr bundle`` the roofline report. They disagreed on 27 December 2026."""
    from vlsr.same_traffic import of_result, waiting_w
    modes = {"leak_saved_j": 0.07, "waiting_saves_w": 5.77}
    report = {"energy_by_component": {"static": 1.158, "static:grid_loss:logic": 0.003, "clock:mxu": 0.4}, "step_time_s": 0.0368, "options": {"array_clock_gating": {"power_modes": modes}}}
    assert of_result(report) == pytest.approx(waiting_w(1.161, 0.0368, modes)) and of_result(report) < 1.161 / 0.0368
    assert of_result({**report, "options": {}}) == pytest.approx(1.161 / 0.0368)
