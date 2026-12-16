"""Composed Gemmini meshes against a macro-routed top record."""

import importlib.util
import json
from pathlib import Path

import pytest

from noblewoods.backends import openroad
from noblewoods.backends.mesh_assembly import compose

SPEC = importlib.util.spec_from_file_location(
    "compare_macro_route", Path(__file__).resolve().parents[1] / "physical/openroad/gemmini/compare_macro_route.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def _record(tmp_path, scale=1.0, status="0"):
    block = next(b for b in openroad.block_library()["blocks"] if b["format"] == "int8")
    array = compose(block, 16, 16)
    record = tmp_path / f"top-int8-16-16-{block['rows']}-{block['columns']}-{block['tile_latency']}-{block['mac_pipeline_stages']}"
    record.mkdir()
    period = round(1000 / array["fmax_ghz"])
    macros = (16 // block["rows"]) * (16 // block["columns"])
    (record / "timing.json").write_text(json.dumps({
        "certified_setup_slack_ns": 0.01, "certified_hold_slack_ns": 0.02, "certified_period_ps": period,
        "cells": {"macros": macros},
        "area_um2": {"core": array["area_mm2"] * 1e6 * scale,
                     "std_cells": (array["area_mm2_cells"] * 1e6 - macros * block["cell_area_um2"]) * scale}}))
    (record / "5_route_drc.rpt").write_text("")
    dynamic_w = 1e-3 * (1000 / period) * (array["idle_pj_per_cycle"] + 256 * array["energy_pj_per_mac"])
    window = {"period_ps": period, "mismatches": 0, "outputs_checked": 64, "power_w": {"total": {"total_w": 0.0}}}
    (record / "top-activity.json").write_text(json.dumps({"real": [window, window]}))
    # The block ran at twice the routed period, so its switching power doubles at the routed period.
    block_window = {"period_ps": 2 * period, "mismatches": 0, "outputs_checked": 64, "power_w": {"total": {
        "leakage_w": array["leakage_w"] / macros, "internal_w": dynamic_w / macros / 2, "switching_w": 0.0}}}
    block_record = tmp_path / f"block-int8-{block['rows']}-{block['columns']}-{block['tile_latency']}-{block['mac_pipeline_stages']}"
    block_record.mkdir()
    (block_record / "activity.json").write_text(json.dumps({"real": [block_window]}))
    (block_record / "macro.sha256").write_text("digest  MeshBlock.lib\n")
    (record / "block-macro.sha256").write_text("digest  MeshBlock.lib\n")
    arc = """      timing() {{
        timing_sense : positive_unate;
        timing_type : {role}_clock_tree_path;
        cell_rise(scalar) {{
          values("{rise}");
        }}
        cell_fall(scalar) {{
          values("{fall}");
        }}
      }}
"""
    (block_record / "MeshBlock.lib").write_text('    pin("clock") {\n' + arc.format(role="min", rise="0.28158", fall="0.29493")
                                               + arc.format(role="max", rise="0.32911", fall="0.34622") + "    }\n")
    (record / "phase-times.tsv").write_text(f"stage\twall_seconds\texit_status\nroute\t12.5\t{status}\n")
    return record


def test_matching_record_has_small_error_and_stage_times(tmp_path):
    row = module.compare(_record(tmp_path))
    assert row["mesh"] == [16, 16]
    assert all(abs(e) < 2e-3 for e in row["relative_error"].values())
    assert row["stage_wall_seconds"] == {"phase-times/route": 12.5}


def test_area_error_follows_the_routed_record(tmp_path):
    row = module.compare(_record(tmp_path, scale=1.25))
    assert row["relative_error"]["core_area_mm2"] == pytest.approx(1 / 1.25 - 1)


def test_failed_stage_is_refused(tmp_path):
    with pytest.raises(ValueError, match="exited 1"):
        module.compare(_record(tmp_path, status="1"))


def test_whole_design_power_counts_the_macros_and_insertion_delay(tmp_path):
    record = _record(tmp_path)
    row = module.compare(record)
    assert row["routed"]["top_level_cell_power_w"] == 0.0
    assert row["routed"]["macro_power_w"] == pytest.approx(row["composed"]["active_power_w"])
    assert row["block_clock_insertion_ns"] == {"min": 0.28158, "max": 0.34622}
    assert row["routed"]["hold_slack_ns"] == 0.02
    assert set(row["sources_sha256"]) == {f"{record.name}/timing.json", f"{record.name}/top-activity.json",
                                          "block-int8-8-8-0-0/activity.json", "block-int8-8-8-0-0/MeshBlock.lib"}


def test_record_with_another_macro_is_refused(tmp_path):
    record = _record(tmp_path)
    (record / "block-macro.sha256").write_text("other  MeshBlock.lib\n")
    with pytest.raises(ValueError, match="placed macro differs"):
        module.compare(record)


def test_abstract_without_insertion_delay_is_refused(tmp_path):
    record = _record(tmp_path)
    (record.parent / "block-int8-8-8-0-0" / "MeshBlock.lib").write_text('pin("clock") { }\n')
    with pytest.raises(ValueError, match="clock_tree_path"):
        module.compare(record)
