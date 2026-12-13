"""noblewoods/derivations/sram_openram.py: SRAM leakage structure, bank conflicts, published JSON.

Fast and pure python: reads data/derivations/sram_openram{,_spice}.json and data/openram/freepdk45.json;
no ngspice or OpenRAM run."""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from noblewoods.derivations import sram_openram as so

pytestmark = pytest.mark.skipif(not so.JSON_PATH.exists() or not so.SPICE_PATH.exists(),
                                reason="run python -m noblewoods.derivations.sram_openram spice / publish")


@pytest.fixture(scope="module")
def spice():
    return so.prepared_spice()


@pytest.fixture(scope="module")
def pub():
    return so.load_published()


# ---- bank conflicts ----------------------------------------------------------------------------

def test_strecker_closed_form():
    assert so.strecker_fraction(1, 1) == 1.0
    assert so.strecker_fraction(1, 4) == pytest.approx(0.25)
    assert so.strecker_fraction(2, 2) == pytest.approx(0.75)
    assert so.strecker_fraction(512, 512) == pytest.approx(1 - (1 - 1 / 512) ** 512)
    assert so.strecker_fraction(10 ** 6, 10 ** 6) == pytest.approx(1 - 1 / math.e, abs=1e-5)


def test_retry_model_limits():
    # whole-level rows never conflict; one row per cycle at full width
    assert so.retry_fraction(64, 64, row_words=64, cycles=200) == pytest.approx(1.0)
    # one bank: always busy
    assert so.retry_fraction(1, 3, cycles=200) == pytest.approx(1.0)
    # Bhandarkar's closed model with as many requests as banks is below Strecker's bound
    b = so.retry_fraction(512, 512, cycles=1500)
    assert 0.57 < b < so.strecker_fraction(512, 512)
    # more requests in flight -> more banks busy
    assert so.retry_fraction(512, 2048, cycles=800) > so.retry_fraction(512, 1024, cycles=800) > b


def test_published_bank_conflict_rows(pub):
    rows = {r["row_bytes"]: r for r in pub["bank_conflict"]["sram"]["rows"]}
    assert rows[8]["strecker_aligned"] == pytest.approx(so.strecker_fraction(512, 512))
    assert rows[4096]["retry_window1_aligned"] == pytest.approx(1.0)
    assert 0.57 < rows[8]["retry_window1_aligned"] < 0.60


# ---- leakage structure ---------------------------------------------------------------------------

def test_cell_counts_match_netlists(spice):
    for m in spice["macros"] + [spice["temperature_probe"]]:
        c = so.openram_cells(m["rows"], m["cols"])
        assert m["counts"]["cell_1rw"] == c["array"], m["macro"]
        assert m["counts"]["replica_cell_1rw"] == c["replica"], m["macro"]
        assert m["counts"]["dummy_cell_1rw"] == c["dummy"], m["macro"]


def test_cell_leakage_physics(spice):
    t = spice["cell"]["temps_c"]
    for key in ("bitlines_vdd_w", "column_floating_w_per_cell", "vdd_supply_only_w"):
        v = spice["cell"][key]
        assert all(b > a for a, b in zip(v, v[1:])), key          # leakage rises with temperature
    for i in range(len(t)):
        assert spice["cell"]["column_floating_w_per_cell"][i] < spice["cell"]["bitlines_vdd_w"][i]
        assert spice["cell"]["vdd_supply_only_w"][i] < spice["cell"]["bitlines_vdd_w"][i]
        assert spice["cell"]["column_bitline_v"][i] < 0.5             # idle floating bitlines leak down
    # far below OpenRAM's analytical placeholder x the table's calibration (1 nW x 20.6 per cell)
    assert so.cell_leakage_w(25, spice=spice) < 10e-9
    with pytest.raises(ValueError):
        so.cell_leakage_w(200, spice=spice)


def test_array_block_predicted_without_fit(spice, pub):
    v = so.validate_leakage(spice)
    # the array's own supply current = cells x the single-cell VDD leakage, no fitted parameter
    assert v["max_abs_array_block_rel_err"] < 0.03
    assert v["max_abs_rel_err"] == pytest.approx(pub["leakage_validation"]["max_abs_rel_err"], rel=1e-9)
    assert v["max_abs_rel_err"] < 0.10
    for r in v["rows"]:
        assert abs(r["settling_rel"]) < 0.05, r                      # the transient had settled
        if r["temp_c"] == 25 and r.get("openram_reported_w"):
            # OpenRAM's reported 'leakage' is not the idle leakage: several times the settled value
            assert r["openram_reported_w"] > 2 * r["spice_w"], r["macro"]


def test_preset_levels(spice, pub):
    p = so.preset_leakage(spice)
    assert p["sram"]["sub_banks"] == 2048 and p["sram"]["sub_bank"]["rows"] == 256
    for lvl in ("sram", "acc"):
        m = p[lvl]["model"]
        assert (m["25C_precharged"]["leakage_w"] < m["85C_precharged"]["leakage_w"]
                < m["105C_precharged"]["leakage_w"])
        assert m["85C_floating_lower_bound"]["leakage_w"] < m["85C_precharged"]["leakage_w"]
        assert m["85C_precharged"]["leakage_w"] == pytest.approx(
            pub["preset_leakage"][lvl]["model"]["85C_precharged"]["leakage_w"], rel=1e-9)
    # cells dominate a 256 x 256 bank
    parts = p["sram"]["model"]["85C_precharged"]["parts_w"]
    assert parts["cells"] > 0.8 * sum(parts.values())


def test_self_consistent_temperature_converges():
    r = so.self_consistent_temperature(10.0, lambda t: 0.01 * t, ambient_c=45.0, r_th_k_per_w=0.3)
    # T = 45 + 0.3 (10 + 0.01 T)  ->  T = 48 / 0.997
    assert r["temp_c"] == pytest.approx(48 / 0.997, abs=1e-3)


# ---- energy, area, provenance --------------------------------------------------------------------

def test_energy_points_rederived(pub):
    e = pub["energy"]
    for p in e["points"]:
        # removing the true (DC) leakage instead of OpenRAM's settling power raises E_dyn
        assert p["read_dyn_dc_pj"] > p["read_dyn_table_pj"]
        assert p["read_dyn_dc_pj"] < p["read_total_pj"]
    assert e["read_ratio_dc"]["n"] == 2


def test_area_from_layout(pub):
    a = pub["area"]
    assert 0.9 < a["cell_area_um2"] < 1.0                            # FreePDK45 cell_1rw boundary 0.705 x 1.345 um
    effs = [m["array_efficiency"] for m in a["macros"]]
    assert all(0 < x < 1 for x in effs)


def test_provenance(pub):
    prov = pub["provenance"]
    assert prov["spice_record"]["sha256"] == hashlib.sha256(so.SPICE_PATH.read_bytes()).hexdigest()
    assert len(prov["openram_table"]["sha256"]) == 64
    assert json.loads(so.SPICE_PATH.read_text())["tools"]["openram"] == "1.2.48"


def test_per_cell_model_cross_checks_the_backend_leakage(pub):
    """One source: the presets take the openram backend's structural idle leakage (full netlist, precharge held
    on, data/openram/freepdk45.json). This module's per-cell model (cells x ngspice DC cell leakage + a periphery
    fitted on a 16 x 8 macro) is a cross-check only. Expected gap: the model is 29-39% below the backend at 25 C
    and 17-29% below at 50 C, because its periphery, fitted on a 16-word macro, misses most of the per-macro fixed
    leakage of the control logic, delay chain and flops (the backend's fit has 23.5 uW per macro), and its
    temperature rise is the cell's (x1.51 from 25 to 50 C) where the full macro measured x1.295 (periphery
    leakage rises less with temperature)."""
    from noblewoods.backends import openram as orb

    sp = so.prepared_spice()
    for words, bits in ((256, 32), (512, 32), (256, 64), (512, 64)):
        sh = so.bank_shape(words, bits)
        for t, (lo, hi) in ((25, (-0.45, -0.25)), (50, (-0.33, -0.12))):
            model = so.model_terms(sh["rows"], sh["cols"], bits, t, sp)["total"]
            backend = orb.macro("freepdk45", words, bits, 1, "1rw", temp_c=t)["leakage_w"]
            assert lo < model / backend - 1 < hi, (words, bits, t, model, backend)
    tr = orb.leakage_temperature_ratio("freepdk45", 50)
    assert 1.2 < tr["ratio"] < 1.4 and tr["n"] >= 1
    with pytest.raises(ValueError):
        orb.macro("freepdk45", 1024, 64, 1, "1rw", leakage="structural")          # one source: the table
    with pytest.raises(LookupError):
        orb.leakage_temperature_ratio("freepdk45", 105)                         # no extrapolation

