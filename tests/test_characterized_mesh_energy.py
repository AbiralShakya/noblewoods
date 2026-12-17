"""Exact-geometry measured energies for composed Gemmini meshes."""

import copy
import json
from pathlib import Path

import pytest

from noblewoods.backends import openroad
from noblewoods.design import evaluate_config
from noblewoods.logic import logic_profile

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/design/bf16_mesh64.yaml"
KEY = ("nangate45", "bf16", 64, 64, 1, 1, 0, 2, 2)


def _record():
    return copy.deepcopy(openroad.characterized_energy()[KEY])


def test_energies_are_derived_from_the_four_windows_once():
    record = _record()
    energy, residual = openroad.characterized_window_energy(record)
    period, windows = record["measured_period_ps"], record["windows"]
    dynamic = {n: (w["internal_w"] + w["switching_w"]) * period for n, w in windows.items()}
    assert energy["energy_pj_per_mac"] == pytest.approx((dynamic["stationary"] - dynamic["idle"]) / 4096)
    assert energy["weight_shift_pj_per_write"] == pytest.approx((dynamic["shift"] - dynamic["idle"]) / 4096)
    assert energy["idle_pj_per_cycle"] == pytest.approx(dynamic["idle"])
    assert energy["leakage_w"] == windows["idle"]["leakage_w"]
    assert 0 < energy["internal_pj_per_mac"] < energy["energy_pj_per_mac"]
    assert abs(residual) < 1e-3 * dynamic["mixed"]


@pytest.mark.parametrize("change, message", [
    (lambda r: r["windows"]["idle"].update(mismatches=1), "not a clean capture"),
    (lambda r: r["windows"]["shift"].update(period_ps=3000), "not a clean capture"),
    (lambda r: r["windows"].pop("mixed"), "stationary, idle, shift and mixed"),
    (lambda r: r.update(macs_per_cycle=2048), "PE count"),
    (lambda r: r["windows"]["stationary"].update(internal_w=r["windows"]["idle"]["internal_w"] - 1), "internal share"),
])
def test_unclean_or_inconsistent_windows_are_refused(change, message):
    record = _record()
    change(record)
    with pytest.raises(ValueError, match=message):
        openroad.characterized_window_energy(record)


def test_matching_geometry_takes_measured_energy_and_keeps_composed_area_and_compact_estimate():
    measured = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    composed = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2, energy="composed", clock="composed")
    record = openroad.characterized_energy()[KEY]
    for field in openroad.ENERGY_FIELDS:
        assert measured[field] == record["energy"][field]
        assert measured["characterized_energy"]["composed_energy"][field] == composed[field]
    assert measured["area_mm2"] == composed["area_mm2"] and measured["composed"] is True
    assert measured["reference_clock"]["estimated_compact_fmax_ghz"] == composed["fmax_ghz"]
    assert measured["fmax_ghz"] == min(composed["fmax_ghz"], 1000 / 3600)
    assert measured["reference_clock"]["reference_period_ps"] == 3600
    assert "not signed off" in measured["reference_clock"]["basis"]
    assert measured["characterized_energy"]["limitations"]
    assert "post-layout simulation estimates" in measured["source"] and "signed off at" in measured["source"]
    assert measured["characterized_energy"]["signoff"]["structure"].startswith("circuit characterization test structure")


@pytest.mark.parametrize("fmt, rows, columns, stages", [("bf16", 64, 32, 2), ("bf16", 32, 32, 2), ("int8", 64, 64, 0)])
def test_other_geometries_are_not_rescaled(fmt, rows, columns, stages):
    mesh = openroad.matrix_mesh(fmt, rows, columns, mac_pipeline_stages=stages)
    assert "characterized_energy" not in mesh
    assert mesh == openroad.matrix_mesh(fmt, rows, columns, mac_pipeline_stages=stages, energy="composed", clock="composed")


def test_matrix_columns_select_the_physical_bf16_mesh_and_defaults_are_unchanged():
    default = logic_profile("banked_45nm", formats=["int8", "bf16"], matrix_rows=64)
    assert {f: (m["rows"], m["columns"]) for f, m in default["matrix"]["meshes"].items()} == {
        "int8": (64, 64), "bf16": (64, 32)}
    assert not any("characterized_energy" in m for m in default["matrix"]["meshes"].values())
    wide = logic_profile("banked_45nm", formats=["bf16"], matrix_rows=64, matrix_columns={"bf16": 64})
    unit = wide["compute"][0]
    assert wide["matrix"]["mac_pipeline_stages"] == 2 and unit["macs_per_pe_per_cycle"] == {"bf16": 1.0}
    assert unit["energy_pj_per_mac"]["bf16"] == openroad.characterized_energy()[KEY]["energy"]["energy_pj_per_mac"]
    assert wide["matrix"]["clock_ghz"] == pytest.approx(1000 / 3600)
    assert "not signed off" in unit["assumptions"]["freq_ghz"]
    assert "Post-layout simulated per-event" in unit["assumptions"]["energy_pj_per_mac"]
    composed = logic_profile("banked_45nm", formats=["bf16"], matrix_rows=64, matrix_columns={"bf16": 64},
                             matrix_energy="composed")
    assert composed["compute"][0]["energy_pj_per_mac"]["bf16"] != unit["energy_pj_per_mac"]["bf16"]


@pytest.mark.parametrize("options, message", [
    ({"matrix_columns": {"int8": 64}}, "maps installed formats"),
    ({"matrix_columns": {"bf16": 0}}, "positive integer"),
    ({"matrix_columns": {"bf16": 60}}, "no qualified Gemmini bf16 64×60"),
    ({"matrix_energy": "fitted"}, "characterized or composed"),
    ({"matrix_clock": "fast"}, "auto or composed"),
])
def test_impossible_geometry_or_energy_source_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        logic_profile("banked_45nm", formats=["bf16"], matrix_rows=64, **options)


def test_example_end_to_end_uses_measured_energy_against_identical_composition(tmp_path):
    import yaml

    measured = evaluate_config(EXAMPLE)
    config = yaml.safe_load(EXAMPLE.read_text())
    config["workload"]["model"] = str(EXAMPLE.parent / config["workload"]["model"])
    config["hardware"]["logic"]["matrix_energy"] = "composed"
    composed = evaluate_config(config)
    mesh = measured["hardware"]["logic"]["matrix"]["meshes"]["bf16"]
    assert (mesh["rows"], mesh["columns"], mesh["reference_clock"]["reference_period_ps"]) == (64, 64, 3600)
    assert mesh["characterized_energy"]["file"] == "data/openroad/nangate45_gemmini_characterized_energy.json"
    other = composed["hardware"]["logic"]["matrix"]["meshes"]["bf16"]
    assert "characterized_energy" not in other and "reference_clock" in other and other["area_mm2"] == mesh["area_mm2"]
    # Same clock, energies only: no power or thermal limit binds this example, so timing is identical.
    assert measured["results"]["effective_clock_ghz"] == composed["results"]["effective_clock_ghz"]
    assert measured["results"]["throttle_factor"] == composed["results"]["throttle_factor"] == 1
    assert measured["results"]["tokens_per_s"] == pytest.approx(composed["results"]["tokens_per_s"], rel=1e-9)
    assert measured["results"]["tokens_per_j"] != pytest.approx(composed["results"]["tokens_per_j"], rel=1e-3)


@pytest.mark.parametrize("period", [float("nan"), float("inf"), 0, -3600, "3600"])
def test_nonfinite_or_nonpositive_period_is_refused(period):
    record = _record()
    record["measured_period_ps"] = period
    with pytest.raises(ValueError, match="finite positive"):
        openroad.characterized_window_energy(record)


@pytest.mark.parametrize("field, value", [("period_ps", float("nan")), ("period_ps", float("inf")), ("period_ps", 0),
                                          ("setup_slack_ns", float("nan")), ("hold_slack_ns", float("-inf")),
                                          ("hold_slack_ns", -0.001), ("period_ps", 3000)])
def test_signoff_must_be_finite_nonnegative_at_the_simulated_period(field, value):
    record = _record()
    record["signoff"][field] = value
    with pytest.raises(ValueError, match="signed-off period with non-negative slack"):
        openroad._check_signoff(record, KEY)
    openroad._check_signoff(_record(), KEY)


def test_limitations_state_simulation_scope_and_per_instance_level_sums():
    limits = " ".join(openroad.characterized_energy()[KEY]["limitations"])
    assert "not a silicon measurement" in limits and "36-cycle" in limits and "driver" in limits
    assert "sum of its instances" in limits and "reticle" in limits
