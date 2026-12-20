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


def test_matching_geometry_takes_the_folded_record_energy_estimated_area_and_signed_off_clock():
    measured = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    composed = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2, energy="composed", clock="composed",
                                    area="composed")
    record = openroad.characterized_energy()[KEY]
    assert record["floorplan"]["name"] == "folded" and record["floorplan"]["compact"] is True
    for field in openroad.ENERGY_FIELDS:
        assert measured[field] == record["energy"][field]
        assert measured["characterized_energy"]["composed_energy"][field] == composed[field]
    area = measured["characterized_area"]
    assert measured["area_mm2"] == area["value_mm2"] == pytest.approx(31.237 / 0.70, abs=5e-4)
    assert area["estimate"] is True and area["implemented_die_mm2"] == 232.362
    assert area["composed_area_mm2"] == composed["area_mm2"] != measured["area_mm2"]
    assert measured["reference_clock"]["estimated_compact_fmax_ghz"] == composed["fmax_ghz"]
    assert measured["fmax_ghz"] == min(composed["fmax_ghz"], 1000 / 3640)
    assert measured["reference_clock"]["reference_period_ps"] == 3640
    assert measured["reference_clock"]["signoff"]["failing_period_ps"] == 3600
    assert "not signed off" in measured["reference_clock"]["basis"]
    assert measured["characterized_energy"]["limitations"]
    assert "estimated from the measured cells of" in measured["source"] and "signed off at" in measured["source"]
    assert measured["characterized_energy"]["signoff"]["structure"].startswith("folded hierarchical implementation")


def test_strip_record_alone_keeps_the_composed_area_and_its_own_clock(table):
    table(_strip_only)
    measured = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    composed = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2, energy="composed", clock="composed")
    assert "characterized_area" not in measured and measured["area_mm2"] == composed["area_mm2"]
    assert measured["fmax_ghz"] == min(composed["fmax_ghz"], 1000 / 3600)
    assert measured["reference_clock"]["reference_period_ps"] == 3600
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
    assert wide["matrix"]["clock_ghz"] == pytest.approx(1000 / 3640)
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
    assert (mesh["rows"], mesh["columns"], mesh["reference_clock"]["reference_period_ps"]) == (64, 64, 3640)
    assert mesh["characterized_energy"]["file"] == "data/openroad/nangate45_gemmini_characterized_energy.json"
    other = composed["hardware"]["logic"]["matrix"]["meshes"]["bf16"]
    assert "characterized_energy" not in other and "reference_clock" in other and other["area_mm2"] == mesh["area_mm2"]
    assert mesh["characterized_area"]["estimate"] is True and mesh["characterized_energy"]["floorplan"]["compact"] is True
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
    assert "conservative relative to that area" in limits and "process-antenna" in limits
    strip = next(r for r in json.loads(TABLE.read_text())["records"] if r["floorplan"]["name"] == "single-row strip")
    strip_limits = " ".join(strip["limitations"])
    assert "sum of its instances" in strip_limits and "reticle" in strip_limits


TABLE = Path(__file__).resolve().parents[1] / "data/openroad/nangate45_gemmini_characterized_energy.json"


@pytest.fixture
def table(tmp_path, monkeypatch):
    """Point the record loader at an edited copy of the shipped table."""
    import json

    document = json.loads(TABLE.read_text())
    path = tmp_path / "records.json"

    def load(edit):
        edited = copy.deepcopy(document)
        edit(edited["records"])
        path.write_text(json.dumps(edited))
        openroad.characterization_table.cache_clear()
        return openroad.characterization_table()

    original = openroad.resource_path
    monkeypatch.setattr(openroad, "resource_path",
                        lambda *parts: path if parts[-1] == openroad.CHARACTERIZED else original(*parts))
    yield load
    monkeypatch.undo()
    openroad.characterization_table.cache_clear()


def _qualified_compact(records, area=123.0):
    """A filled copy of the strip record on a compact floorplan, standing in for a real filled record."""
    strip = next(r for r in records if r["status"] == "qualified")
    record = copy.deepcopy(strip)
    record["floorplan"] = {"name": "test compact", "compact": True, "description": "Test fixture."}
    for window in record["windows"].values():
        window["internal_w"] *= 0.9
    if area is not None:
        record["core_area"] = {"value_mm2": area, "source": "Test fixture.", "scope": "Core inside the IO ring.",
                               "estimate": True, "implemented_die_mm2": 232.0}
    record["signoff"]["failing_period_ps"] = 3400
    return record


def _strip_only(records):
    records[:] = [r for r in records if r["floorplan"]["name"] != "folded"]


def _pending(record):
    """The record as it stands before its implementation is recorded: geometry and floorplan only."""
    return {**{k: record[k] for k in ("format", "rows", "columns", "tile_rows", "tile_columns", "tile_latency",
                                      "output_delay", "mac_pipeline_stages", "floorplan", "macs_per_cycle",
                                      "weight_writes_per_cycle")},
            "status": "pending", "pending": "Implementation not recorded yet.",
            "windows": None, "measured_period_ps": None, "measured_supply_v": None,
            "signoff": {"file": None, "implementation": "hierarchical", "period_ps": None, "setup_slack_ns": None,
                        "hold_slack_ns": None, "io_delay_ps": None, "failing_period_ps": None, "structure": None},
            "core_area": {"value_mm2": None, "source": None, "scope": None},
            "power_record_sha256": None, "windows_scope": None, "limitations": [], "source": None}


def _pend_folded(records):
    records[1] = _pending(records[1])


def test_shipped_folded_record_is_qualified_and_applies():
    assert not openroad.pending_characterizations()
    applied = openroad.characterized_energy()[KEY]
    assert applied["status"] == "qualified" and applied["floorplan"]["name"] == "folded"
    mesh = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    assert mesh["characterized_energy"]["floorplan"]["name"] == "folded"
    assert mesh["characterized_area"]["value_mm2"] == applied["core_area"]["value_mm2"]


def test_pending_record_is_listed_and_never_applied(table):
    table(_pend_folded)
    pending = openroad.pending_characterizations()
    assert [(p["key"], p["floorplan"]) for p in pending] == [(KEY, "folded")]
    assert pending[0]["pending"]
    applied = openroad.characterized_energy()[KEY]
    assert applied["status"] == "qualified" and applied["floorplan"]["name"] == "single-row strip"
    mesh = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    assert mesh["characterized_energy"]["floorplan"]["name"] == "single-row strip"
    assert "characterized_area" not in mesh


def test_compact_qualified_record_applies_with_its_area_and_bracket(table):
    selected = table(lambda records: records.__setitem__(1, _qualified_compact(records)))["selected"][KEY]
    assert selected["floorplan"]["name"] == "test compact"
    composed = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2, energy="composed", clock="composed",
                                    area="composed")
    mesh = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    assert mesh["area_mm2"] == 123.0 and mesh["characterized_area"]["composed_area_mm2"] == composed["area_mm2"]
    assert mesh["characterized_area"]["scope"] == "Core inside the IO ring."
    assert mesh["characterized_area"]["estimate"] is True and mesh["characterized_area"]["implemented_die_mm2"] == 232.0
    assert "estimated from the measured cells of" in mesh["source"]
    assert mesh["energy_pj_per_mac"] == selected["energy"]["energy_pj_per_mac"]
    assert mesh["reference_clock"]["signoff"]["failing_period_ps"] == 3400
    kept = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2, area="composed")
    assert kept["area_mm2"] == composed["area_mm2"] and "characterized_area" not in kept
    assert kept["energy_pj_per_mac"] == mesh["energy_pj_per_mac"]


def test_non_compact_record_never_supplies_area(table):
    def edit(records):
        _strip_only(records)
        records[0]["core_area"] = {"value_mm2": 226.09, "source": "Strip core.", "scope": "Whole strip core.",
                                   "estimate": False}
    table(edit)
    mesh = openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2)
    assert "characterized_area" not in mesh
    assert mesh["area_mm2"] == openroad.matrix_mesh("bf16", 64, 64, mac_pipeline_stages=2, area="composed")["area_mm2"]


@pytest.mark.parametrize("edit, message", [
    (lambda rs: (_pend_folded(rs), rs[1].update(measured_period_ps=3600)), "carries numbers at measured_period_ps"),
    (lambda rs: (_pend_folded(rs), rs[1]["core_area"].update(value_mm2=1.0)), "carries numbers at core_area.value_mm2"),
    (lambda rs: (_pend_folded(rs), rs[1].update(pending="")), "pending must be nonempty"),
    (lambda rs: (_pend_folded(rs), rs[1].update(status="trial")), "qualified or pending"),
    (lambda rs: (_pend_folded(rs), rs[1].update(status="qualified")), "cannot load"),
    (lambda rs: rs.append(copy.deepcopy(rs[0])), "duplicate record"),
    (lambda rs: rs.extend([_qualified_compact(rs), {**_qualified_compact(rs), "floorplan": {
        "name": "other", "compact": True, "description": "x"}}]), "more than one qualified record"),
    (lambda rs: rs[0]["floorplan"].pop("compact"), "compact flag"),
    (lambda rs: rs.__setitem__(1, {**_qualified_compact(rs), "core_area": {"value_mm2": 1.0, "source": "x"}}),
     "value_mm2, source"),
    (lambda rs: rs.__setitem__(1, {**_qualified_compact(rs), "core_area": {"value_mm2": 1.0, "source": "x",
                                                                           "scope": "y", "estimate": "yes"}}),
     "true or false"),
    (lambda rs: rs.__setitem__(1, _qualified_compact(rs, area=-1.0)), "finite positive area"),
    (lambda rs: rs[0]["signoff"].update(failing_period_ps=3600), "failing_period_ps"),
    (lambda rs: rs[0]["signoff"].update(io_delay_ps=4000), "io_delay_ps"),
])
def test_partial_ambiguous_or_malformed_records_are_refused(table, edit, message):
    with pytest.raises(ValueError, match=message):
        table(edit)


def test_matrix_area_choice_is_validated():
    with pytest.raises(ValueError, match="logic.matrix_area must be characterized or composed"):
        logic_profile("banked_45nm", formats=["bf16"], matrix_rows=64, matrix_area="routed")


@pytest.mark.parametrize("estimate, wording", [(True, "is estimated from the measured cells of"),
                                               (False, "is the measured core of")])
def test_logic_area_note_follows_the_record_and_never_contradicts_it(table, estimate, wording):
    def edit(records):
        record = _qualified_compact(records)
        record["core_area"]["estimate"] = estimate
        records[1] = record
    table(edit)
    notes = logic_profile("banked_45nm", formats=["bf16"], matrix_rows=64,
                          matrix_columns={"bf16": 64})["compute"][0]["assumptions"]
    assert f"BF16 mesh core area {wording}" in notes["area_mm2"]
    assert "block composition" not in notes["energy_pj_per_mac"]
