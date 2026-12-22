"""Sourced SerDes data, the loss-energy fit, the boundary table and the transistor-level link result.

Each physics check compares against a value derived by hand here (stated in the test) or a measurement
file, with a stated tolerance.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from vlsr import serdes_links as sl

ROOT = Path(__file__).resolve().parents[1]


def _num_in_text(value: float, text: str) -> bool:
    """True when the number appears in the text as written (e.g. 4.5 -> '4.5', 38.0 -> '38')."""
    forms = {f"{value:g}", f"{value:.2f}".rstrip("0").rstrip("."), f"{value:.1f}"}
    text = text.replace(",", "")
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", text) for f in forms)


# --- citation fields -------------------------------------------------------------------------------

def test_every_row_has_its_citation_fields():
    rows = sl.load_rows()
    assert len(rows) >= 10
    problems = {r.get("id", "?"): sl.citation_problems(r) for r in rows}
    assert {k: v for k, v in problems.items() if v} == {}


def test_row_ids_are_unique():
    ids = [r["id"] for r in sl.load_rows()]
    assert len(ids) == len(set(ids))


def test_every_stored_number_appears_in_the_quoted_text():
    """Energy (or the power / FoM it is derived from), rate and loss must be readable in title + quotes."""
    missing = []
    for r in sl.load_rows():
        text = " ".join([r["title"]] + list(r["quotes"]))
        e = r["energy"]
        src = {"stated": e.get("value_pj_per_bit"), "derived_from_power": e.get("power_mw"),
               "derived_from_fom": e.get("fom_pj_per_bit_per_db")}[e["basis"]]
        loss = r["loss"]
        if loss.get("components_db"):
            assert sum(loss["components_db"]) == pytest.approx(loss["value_db"]), r["id"]
            loss_vals = [("loss part", v) for v in loss["components_db"]]
        else:
            loss_vals = [("loss", loss["value_db"])]
        for label, v in [("energy", src), ("rate", r["rate_gbps"])] + loss_vals:
            if v is not None and not _num_in_text(float(v), text):
                missing.append((r["id"], label, v))
    assert missing == []


def test_quarantined_dataset_is_gone_and_listed_as_rejected():
    for py in (ROOT / "vlsr").rglob("*.py"):
        assert "ISSCC_SILICON_DATASET =" not in py.read_text(), py
    assert any("ISSCC_SILICON_DATASET" in x["label"] for x in sl.load_rejected())


# --- derived energies, by hand ------------------------------------------------------------------------

def test_energy_derived_from_power_is_power_over_rate():
    rows = {r["id"]: r for r in sl.load_rows()}
    # 460 mW / 112 Gb/s = 4.1071 pJ/b ; 126 mW / 56 Gb/s = 2.25 pJ/b ; 0.055 pJ/b/dB x 26 dB = 1.43 pJ/b
    assert sl.energy_pj_per_bit(rows["ali2020_isscc"]) == pytest.approx(4.1071, abs=1e-4)
    assert sl.energy_pj_per_bit(rows["erett2018_isscc"]) == pytest.approx(2.25, abs=1e-9)
    assert sl.energy_pj_per_bit(rows["javadi2025_cicc"]) == pytest.approx(1.43, abs=1e-9)


# --- fit ---------------------------------------------------------------------------------------------

def test_weighted_fit_recovers_an_exact_line():
    # two points on E = 0.5 + 0.1 L: the weighted least-squares line must pass through both exactly
    rows = [{"energy": {"basis": "stated", "value_pj_per_bit": 1.5}, "loss": {"value_db": 10.0}, "rate_gbps": 1},
            {"energy": {"basis": "stated", "value_pj_per_bit": 4.5}, "loss": {"value_db": 40.0}, "rate_gbps": 1}]
    p = sl.fit_linear(rows)
    assert p["a_pj_per_bit"] == pytest.approx(0.5, abs=1e-9)
    assert p["b_pj_per_bit_per_db"] == pytest.approx(0.1, abs=1e-9)


def test_fit_uses_only_electrical_whole_transceiver_rows_with_loss():
    rows = sl.fit_rows()
    for r in rows:
        assert str(r["link_class"]).startswith("electrical")
        assert r["loss"]["value_db"] is not None
        assert "analog only" not in r["energy"]["scope"]
    train, test = sl.split(rows)
    assert not ({r["id"] for r in train} & {r["id"] for r in test})
    assert len(train) + len(test) == len(rows)


def test_stored_fit_matches_a_fresh_fit_on_the_train_half():
    stored = sl.load_fit()
    train, test = sl.split(sl.fit_rows())
    assert stored["train_ids"] == [r["id"] for r in train]
    assert stored["test_ids"] == [r["id"] for r in test]
    fresh = sl.fit_linear(train)
    for k, v in fresh.items():
        assert stored["params"][k] == pytest.approx(v, rel=1e-12)
    errs = [abs(x["rel_err"]) for x in sl.relative_errors(test, fresh)]
    assert stored["test_median_abs_rel_err"] == pytest.approx(float(np.median(errs)), rel=1e-12)


# --- transistor-level link result ---------------------------------------------------------------------

def _ladder_s21_db(f_hz: float) -> float:
    """|S21| between 50-ohm ports of: 150 fF shunt, 8 x (11.875 ohm series, 137.5 fF shunt), 150 fF shunt."""
    w = 2 * math.pi * f_hz

    def shunt(c):
        return np.array([[1, 0], [1j * w * c, 1]], dtype=complex)

    def series(r):
        return np.array([[1, r], [0, 1]], dtype=complex)

    m = shunt(150e-15)
    for _ in range(8):
        m = m @ series(95.0 / 8) @ shunt(1.1e-12 / 8)
    m = m @ shunt(150e-15)
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    z0 = 50.0
    s21 = 2 / (a + b / z0 + c * z0 + d)
    return 20 * math.log10(abs(s21))


def test_rc_channel_loss_matches_hand_abcd_cascade():
    res = json.loads((sl.DATA_DIR / "spice_opt_result.json").read_text())["channel_ac"]
    # DC: resistive divider 2*50/(50+95+50) -> -5.80 dB
    assert res["s21_dc_db"] == pytest.approx(20 * math.log10(100 / 195), abs=0.05)
    # 4 GHz (Nyquist of 8 Gb/s): exact ABCD cascade of the same ladder, by hand above
    assert res["s21_nyquist_db"] == pytest.approx(_ladder_s21_db(4e9), abs=0.05)


def test_link_optimum_meets_its_measured_constraints():
    res = json.loads((sl.DATA_DIR / "spice_opt_result.json").read_text())
    best = res["best"]
    c = res["constraints_assumed"]
    assert best["bit_errors"] == 0 and best["decisions"] >= 100
    assert best["eye_worst_mv"] >= c["eye_worst_mv_min"]
    assert best["slicer_resolve_worst_ps"] <= c["resolve_ps_max"]
    parts = best["energy_breakdown_pj_per_bit"]
    assert sum(parts.values()) == pytest.approx(best["energy_pj_per_bit"], abs=1e-3)


# --- boundary table -----------------------------------------------------------------------------------

def test_every_boundary_row_has_a_source():
    rows = sl.boundary_table()
    assert rows
    for r in rows:
        s = r["source"]
        assert r["energy_pj_per_bit"] > 0
        if s["kind"] == "own_spice":
            assert s["file"] and s["key"] and len(s["sha256"]) == 64
        else:
            assert s["kind"] == "paper"
            assert s["doi"].startswith("10.") and s["title"] and s["authors"] and s["venue"] and s["year"]


def test_own_spice_boundary_rows_match_their_files():
    checked = 0
    for r in sl.boundary_table():
        s = r["source"]
        if s["kind"] != "own_spice":
            continue
        p = Path(s["file"])
        p = p if p.is_absolute() else ROOT / p
        if not p.exists():
            continue  # chapter results live outside the repository; provenance fields are checked above
        assert hashlib.sha256(p.read_bytes()).hexdigest() == s["sha256"], s["file"]
        checked += 1
    assert checked >= 1


def _resolve(doc, key):
    """Follow a row's key ('a.b[2].c', '[11].e_fj', '["TT_1.1V_27C"].x') into its JSON file."""
    for quoted, name, index in re.findall(r'\["([^"]+)"\]|([^.\[\]]+)|\[(\d+)\]', key):
        doc = doc[int(index)] if index else doc[quoted or name]
    return doc


def test_own_spice_rows_name_a_corner_and_their_key_holds_the_value():
    """Each own row is read from its signed-off file at the stated key and corner, never typed in."""
    checked = 0
    for r in sl.boundary_table():
        s = r["source"]
        if s["kind"] != "own_spice":
            continue
        assert s["corner"], s["file"]
        p = Path(s["file"])
        p = p if p.is_absolute() else ROOT / p
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        value = _resolve(doc, s["key"])
        scale = 1e-3 if s["key"].endswith("_fj") else 1.0
        assert r["energy_pj_per_bit"] == pytest.approx(value * scale, rel=1e-12), s["key"]
        parent = _resolve(doc, s["key"].rsplit(".", 1)[0])
        if isinstance(parent, dict) and "corner" in parent:
            assert parent["corner"] == s["corner"], s["key"]
        checked += 1
    assert checked >= 1


# --- reach / length -----------------------------------------------------------------------------------------------

def test_every_row_has_a_reach_field_with_its_source_or_reason():
    """Each sourced row and boundary-table row carries exactly one of length_mm / reach_m. A number must be readable in
    its quoted sentence (papers) or come with a file/key (own SPICE); a null must say why."""
    rows = [r["reach"] for r in sl.load_rows()] + [r["reach"] for r in sl.boundary_table()]
    for reach in rows:
        keys = [k for k in ("length_mm", "reach_m") if k in reach]
        assert len(keys) == 1, reach
        v = reach[keys[0]]
        if v is None:
            assert str(reach.get("reason") or "").strip(), reach
        elif reach.get("quote"):
            assert _num_in_text(v, reach["quote"]), reach
        else:
            assert str(reach.get("where") or "").strip(), reach


def test_reach_is_never_filled_from_the_class_name():
    """Rows whose quotes state no length stay null even when their class says 'short reach' or 'die-to-die'."""
    for r in sl.load_rows():
        v = r["reach"].get("length_mm", r["reach"].get("reach_m"))
        if v is not None:
            assert r["reach"]["quote"] and r["reach"]["quote"] not in (r["link_class"],)
