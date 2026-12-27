"""repro/array_changes: the frozen predictions are what their equations say, the tables obey the hardware, and the published scores follow from the stored clocks (docs/results/array_changes_blind.md)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "repro/array_changes"
sys.path[:0] = [str(HERE), str(HERE.parent / "tile_schedule")]
import cases  # noqa: E402
import schedule  # noqa: E402
from cases import BASES, CHANGES, C, name  # noqa: E402

FROZEN = {p["case"]: p for p in json.loads((HERE / "predictions.json").read_text())}
RTL = json.loads((HERE / "rtl.json").read_text())


def test_the_two_spreadsheets_are_their_equations():
    for c in BASES + CHANGES:
        p = FROZEN[name(c)]
        assert (p["a"], p["b"], p["b_and_wait"]) == (cases.roofline(c), cases.spreadsheet(c), cases.spreadsheet_and_wait(c))


def test_every_change_does_the_same_work_as_its_start():
    work = lambda c: cases.shape(c)[1] * cases.shape(c)[2] * c.tokens
    assert all(work(c) == work(cases.base(c)) for c in CHANGES) and len(set(CHANGES)) == len(CHANGES) >= 20


@pytest.mark.parametrize("c", [C(32, 16, 2, 1, experts=1), C(64, 16, 1, 1, "bf16", 1), C(32, 8, 1, 2)], ids=name)
def test_a_table_reads_no_sum_early_and_asks_no_macro_twice(c):
    rows, _, found = schedule.table(c)
    written = {}
    for t, row in enumerate(rows):
        read, write = row.get("read"), row.get("write")
        assert not (read and write and read[0] == write[0])
        if read and not read[2]:
            assert written[read[:2]] < t
        if write:
            written[write] = t
    accesses = sum(("read" in r) + ("write" in r) for r in rows)
    columns, arrays, *_ = cases.shape(c)
    assert accesses <= 256 * c.ports / arrays / (columns // 2) * len(rows)          # no more macros than the chip lets work


def test_all_sums_were_right_and_all_careless_ones_were_not():
    assert all((r["wrong"] > 0) if "careless" in n else (r["wrong"] == 0 and r["checked"] == r["expected"]) for n, r in RTL.items())
    assert {name(c) for c in BASES + CHANGES} <= set(RTL)


@pytest.mark.skipif(not shutil.which("verilator"), reason="needs verilator 5")
def test_one_case_again_in_rtl():
    c = C(32, 16, 2, 1, experts=1)
    assert schedule.play(c)["clocks"] == RTL[name(c)]["clocks"]
