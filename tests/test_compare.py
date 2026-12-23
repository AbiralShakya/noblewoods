"""vlsr compare: designs that share an error keep their order, and the verdict follows the share of draws."""
import math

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


def test_same_design_is_tied():
    r = compare.judge(design("a", 1, 1), design("b", 1, 1))
    assert r["speed"]["verdict"] == "tied" and r["speed"]["b_over_a"] == 1.0 and r["built_differently"] == []
    assert r["speed"]["needs_gap"] == pytest.approx(0.0, abs=1e-9)


def test_shared_error_cancels():
    """Everything twice as fast, built the same way: no draw can turn the order round, though each speed is uncertain."""
    r = compare.judge(design("a", 1, 1), design("b", 0.5, 0.5))
    assert r["speed"]["share_of_draws"] == 1.0 and r["speed"]["better"] == "b" and r["speed"]["alone"] > 1.2


def test_own_error_matters():
    small = compare.judge(design("a", 1, 1), design("b", 1, 0.97, built=("h", "other")))
    large = compare.judge(design("a", 1, 1), design("b", 1, 0.3, built=("h", "other")))
    assert small["speed"]["verdict"] in ("tied", "likely") and large["speed"]["verdict"] == "clear"
    assert small["built_differently"] == ["compute:mxu"]


def test_machines_carry_the_public_benchmark_error():
    a, b = design("a", 1, 1, own=False), design("b", 0.8, 0.8, built=("x", "y"), own=False)
    ours = compare.judge(design("a", 1, 1), design("b", 0.8, 0.8, built=("x", "y")))
    assert compare.judge(a, b)["speed"]["needs_gap"] > ours["speed"]["needs_gap"]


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


def test_report_names_both_and_every_source():
    a, b = design("a", 1, 1), design("b", 0.5, 0.5, built=("h", "o"))
    rep = {"model": "m", "phase": "decode", "context": 1, "draws": compare.DRAWS, "points": [compare.judge(a, b)], "corner": compare._row("time", "logic_corner", {}),
           "machine": compare._row("time", "machine", {}), "own_logic": [True, True]}
    text = compare.format_report(rep)
    assert "clear: b" in text and "memory:hbm" in text and "RTL" in text or "A100 matrix products" in text
    assert math.isfinite(rep["points"][0]["speed"]["needs_gap"])
