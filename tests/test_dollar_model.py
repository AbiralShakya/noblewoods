"""Dollar model: sourced input ranges, silicon and package cost against hand numbers, serving cost, flip points."""
from math import exp, pi, sqrt

import pytest

from noblewoods import dollar_model as dm
from noblewoods.cost import negative_binomial_yield


def test_every_input_has_a_source_and_ordered_range():
    for key, row in dm.inputs().items():
        if not isinstance(row, dict):
            continue
        if "by_node" in row:
            for node, r in row["by_node"].items():
                lo, c, hi = r["range"]
                assert lo <= c <= hi and r["source"].strip(), (key, node)
            assert row["favorable"] in ("low", "high")
        elif "range" in row:
            lo, c, hi = row["range"]
            assert lo <= c <= hi and row["source"].strip() and row["favorable"] in ("low", "high"), key
        else:
            assert "value" in row and row["source"].strip(), key


def test_scenarios_pair_favorable_ends():
    assert dm.value("defect_density_per_cm2", "optimistic") < dm.value("defect_density_per_cm2", "pessimistic")
    assert dm.value("hybrid_bond_yield_per_die", "optimistic") > dm.value("hybrid_bond_yield_per_die", "pessimistic")
    assert dm.value("wafer_usd", "central", 5) == 16988


def test_good_die_matches_hand_h100_class():
    # hand (docs/DOLLAR_MODEL_hand.md): 814 mm2, 294 mm usable, D0 0.1, alpha 2, $16,988 wafer -> 60 gross, 0.505, $561
    r = dm.good_die_cost(dm.Die("logic", 814, 5))
    gross = int(pi * 147 ** 2 / 814 - pi * 294 / sqrt(2 * 814))
    assert r["gross_dies"] == gross == 60
    assert r["yield_"] == pytest.approx((1 + 8.14 * 0.1 / 2) ** -2, rel=1e-9)
    assert r["usd"] == pytest.approx(16988 / (60 * r["yield_"]), rel=1e-9) and 540 < r["usd"] < 580


def test_negative_binomial_tends_to_poisson():
    assert negative_binomial_yield(800, 0.1, 1e6) == pytest.approx(exp(-0.8), rel=1e-4)


def test_reticle_refused():
    with pytest.raises(ValueError, match="reticle"):
        dm.good_die_cost(dm.Die("big", 900, 5))


def test_package_assembly_yield_scraps_good_parts():
    p = dm.Package("p", (dm.Die("logic", 400, 7),), hbm_stacks=4, hbm_gb_per_stack=24, interposer_mm2=1600)
    r = dm.package_cost(p)
    parts = r["silicon"] + r["test"] + r["hbm"] + r["interposer"] + r["assembly"]
    assert r["assembly_yield"] == pytest.approx(0.99 ** 5)
    assert r["usd"] == pytest.approx(parts / 0.99 ** 5)
    assert r["hbm"] == pytest.approx(4 * 24 * 8.33)


def test_serving_cost_matches_hand():
    # hand: $2,000, 5 y, 100 %, 700 W x 1.2 x $0.10/kWh, 1,000 tok/s -> $0.036 per million tokens
    r = dm.serving_cost(2000, 1000, 700, overrides=dict(pue=1.2, power_usd_per_kwh=0.10, lifetime_years=5, utilization=1.0))
    cap = 2000 / (5 * 365.25 * 86400); en = 700 * 1.2 * 0.10 / 3.6e6
    assert r["usd_per_mtok"] == pytest.approx((cap + en) / 1000 * 1e6) and r["usd_per_mtok"] == pytest.approx(0.036, abs=0.001)


def test_flip_point_bisection():
    assert dm.flip_point(lambda x: x, lambda x: 2 - x, 0, 2) == pytest.approx(1.0)
    assert dm.flip_point(lambda x: x, lambda x: x + 1, 0, 2) is None


def test_split_flip_falls_with_die_area():
    flips = [dm.split_vs_monolithic(a, 5, interposer_extra_mm2=2 * a)["flip_d0_per_cm2"] for a in (400, 600, 814)]
    assert flips[0] > flips[1] > flips[2] > 0
    r = dm.split_vs_monolithic(600, 5, interposer_extra_mm2=1200)
    f = r["flip_d0_per_cm2"]
    mono = dm.package_cost(dm.Package("m", (dm.Die("l", 600, 5),), overrides={"defect_density_per_cm2": f}))["usd"]
    split = dm.package_cost(dm.Package("s", (dm.Die("c", 300, 5, count=2),), interposer_mm2=1200,
                                       overrides={"defect_density_per_cm2": f}))["usd"]
    assert mono == pytest.approx(split, rel=1e-5)
    assert dm.split_vs_monolithic(1200, 5)["monolithic_allowed"] is False


def test_stacking_flip_is_a_bond_yield():
    r = dm.stacked_vs_planar(600, 200, 5, 5)
    assert 0.8 < r["flip_bond_yield"] < 0.99
    hi = dm.stacked_vs_planar(600, 200, 5, 5, scenario="central")
    assert hi["stacked_usd"] < hi["planar_usd"]          # at the central 0.99 bond yield, above the flip
