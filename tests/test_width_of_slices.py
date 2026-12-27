"""Slices of 4, 8 and 16 columns: the counted registers, the rule for the core's width, and the fit's arithmetic."""
import importlib.util, json, pathlib, subprocess, sys
import pytest

from pathlib import Path

if not (Path(__file__).resolve().parents[1] / "repro/array_width/width_records.json").exists():
    pytest.skip("its stored runs, repro/array_width/width_records.json, are not in the repository yet", allow_module_level=True)
HERE = pathlib.Path(__file__).resolve().parents[1] / "repro" / "array_width"
spec = importlib.util.spec_from_file_location("width_forms", HERE / "width_forms.py"); forms = importlib.util.module_from_spec(spec); spec.loader.exec_module(forms)
records = json.loads((HERE / "width_records.json").read_text())


def test_counted_skew_registers_are_the_netlists():
    for r in records: assert forms.bits(r["load_rows"], r["columns"]) == r["flip_flops"]["weight skew"]


def test_fit_passes_through_4_and_8_columns_and_is_scored_on_16():
    s = [{"columns": c, "y": 3 + 2 * c} for c in (4, 8, 16)]
    line, constants = forms.fit("two", lambda r: r["y"], lambda r: r["columns"], s[:2])
    assert constants == [3, 2] and line(s[2]) == 35
    rows = forms.study(records)
    assert {r["design"] for r in rows} >= {"A", "D"}
    for r in rows:
        if r["found_16"] is not None: assert r["residual_16_percent"] == pytest.approx(100 * (r["found_16"] / r["predicted_16"] - 1), abs=0.15)


def test_every_slice_routed_and_a_d_column_keeps_its_width():
    assert all(r["drc_violations"] == 0 and r["tracks_over"] == 0 for r in records)
    for r in records:
        if r["design"] in "DW": assert (r["core_um"][0] - r["triangle_um"]) / r["columns"] == pytest.approx(55.5, abs=1.2)


def test_width_rule_reads_a_hierarchical_netlist(tmp_path):
    (tmp_path / "x.lib").write_text('\ncell ("BIG") {\n area : 1000.0;\n}\ncell ("SMALL") {\n area : 10.0;\n}\n')
    (tmp_path / "x.v").write_text("module sub(a);\n  BIG u1 (\n    .A(a));\n  SMALL u2 (\n    .A(a));\nendmodule\nmodule slice(a);\n" + "".join(f"  sub s{i} (\n    .a(a));\n" for i in range(600)) + "endmodule\n")
    r = subprocess.run([sys.executable, "-I", str(HERE / "width_wider.py"), str(tmp_path / "x.v"), str(tmp_path / "x.lib"), "8"], capture_output=True, text=True, check=True)
    assert "cells 606000 um2" in r.stderr and float(r.stdout) == pytest.approx(444 / (1 - 76544 / 606000) - float(r.stderr.split("WIDER ")[1].split(",")[0]), abs=0.11)
