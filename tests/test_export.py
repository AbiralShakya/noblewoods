"""The step as tables (vlsr/export.py): nothing lost on the way to a spreadsheet."""
import csv
import json

import pytest

import vlsr
from vlsr.cli import main

POINT = dict(batch=2, context=512)


def test_the_operations_add_up_to_the_step(tmp_path):
    assert main(["roofline", "smollm2_135m", "nw45_final_fast", "--batch", "2", "--ctx", "512", "--data", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())["summary"]
    ops = list(csv.DictReader((tmp_path / "operations.csv").open()))
    background = list(csv.DictReader((tmp_path / "background.csv").open()))
    assert sum(float(op["time_s"]) for op in ops) == pytest.approx(report["step_time_s"], rel=1e-9)
    assert sum(float(op["energy_j"]) for op in ops) + sum(float(row["energy_j"]) for row in background) == pytest.approx(report["step_energy_j"], rel=1e-6)
    for op in ops:                                   # no resource needs longer than the operation lasts
        assert max((float(v) for k, v in op.items() if k.startswith("t_") and v), default=0.0) <= float(op["time_s"]) * (1 + 1e-9)
    assert any(row["source"] for row in csv.DictReader((tmp_path / "resources.csv").open()))


def test_python_gives_the_same_rows():
    tables = vlsr.tables("smollm2_135m", "nw45_final_fast", **POINT)
    assert set(tables) == {"operations", "resources", "background", "traffic", "occupancy", "working_set", "mapping"} and tables["operations"][0]["operation"]
    assert all(len({tuple(row) for row in table}) == 1 for table in tables.values())            # one set of columns, as a DataFrame wants


def test_time_outside_the_operations_has_a_row_of_its_own():
    """An A100's step is mostly kernel launches, which no operation owns."""
    from vlsr import bundled, export
    report, result = export.capture(bundled.model("smollm2_135m"), "nvidia_a100_sxm4_80gb", batch=2, context=512)
    operations = export.rows(report, result)["operations"]
    assert operations[-1]["operation"] == "(launch)" and operations[-1]["time_s"] > 0.5 * report["summary"]["step_time_s"]
    assert sum(row["time_s"] for row in operations) == pytest.approx(report["summary"]["step_time_s"], rel=1e-12)
