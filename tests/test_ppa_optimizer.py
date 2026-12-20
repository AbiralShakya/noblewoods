"""Acceptance tests for the PPA optimizer, from stored runs only (no simulator run)."""
import pytest

from noblewoods import ppa_optimizer as O

pytestmark = pytest.mark.skipif(not (O.R / "dossier/data/mbu_ops_pf_b1.json").exists(), reason="stored ledgers not found")


def test_reproduces_stored_designs_on_the_path():
    want = {"pf_b1", "pf_b16", "vl4_pf_b1", "vl4_pf_b16"}
    for r in O.validate():
        if r["tag"] in want:
            assert abs(r["err_pct"]) < 2.0, r


def test_balance_matches_exhaustive_grid():
    for b in (1, 16):
        for B in (10, 20, 40):
            assert O.balance(B, b)["result"]["tok_s"] >= O.exhaustive(B, b)["tok_s"] * 0.999


def test_pareto_front_is_nondominated():
    front = O.pareto(16)
    for a in front:
        assert not any(o["tok_s"] >= a["tok_s"] and o["j_tok"] <= a["j_tok"] and o["area_mm2"] <= a["area_mm2"] and
                       (o["tok_s"], o["j_tok"], o["area_mm2"]) != (a["tok_s"], a["j_tok"], a["area_mm2"]) for o in front)
