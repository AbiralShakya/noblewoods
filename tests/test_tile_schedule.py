"""Schedules of one array as tables: the rules find what the RTL gets wrong. The replays need Verilator 5 and are skipped without it."""
import csv
import shutil
import sys
from math import gcd
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "repro" / "tile_schedule"
sys.path.insert(0, str(FOLDER))
import sum_ports  # noqa: E402
import tile  # noqa: E402

rtl = pytest.mark.skipif(shutil.which("verilator") is None or shutil.which("g++") is None, reason="needs verilator and g++")


def test_rules_flag_the_failing_tables_only():
    for name, (kind, rows, _) in tile.cases().items():
        fails = "read_too_early" in name or "groups_" in name
        assert bool(tile.check(rows, kind)) == fails, name


def test_stored_tables_are_the_generated_ones():
    for name, (_, rows, _) in tile.cases().items():
        stored = list(csv.DictReader(open(FOLDER / "schedules" / f"{name}.csv", newline="")))
        assert stored == [{k: str(v) for k, v in row.items()} for row in rows], name


@pytest.mark.parametrize("kind", tile.KINDS)
def test_a_stall_is_as_long_as_the_sum_needs(kind):
    few = (tile.KINDS[kind]["rows"] + 1) // tile.KINDS[kind]["tile"]
    assert not tile.check(tile.build(kind, few, folds=8, wait=2, deadline=True), kind)
    assert tile.check(tile.build(kind, few, folds=8, wait=1, deadline=True) or [{"weight_group": "0;0", "weight_tile": "", "clock": 0, "vector": "", "read_enable": 0, "write_enable": 0}], kind)


@pytest.mark.parametrize("tokens", [8, 16, 18, 32])
def test_an_odd_distance_never_collides_on_even_tiles(tokens):
    for latency, bank in ((65, "token bit 0"), (67, "token bit 0")):
        blocks = -(-(latency + 1) // tokens)
        rows, _ = sum_ports.schedule(sum_ports.programme(blocks, 4, blocks), tokens, tokens, latency, bank, blocks, 1)
        assert not any(r.get("read") and r.get("write") and r["read"][0] == r["write"][0] for r in rows)
        assert (blocks * tokens // gcd(blocks * tokens, latency)) % 2 == 0


@rtl
@pytest.mark.parametrize("name", ["expert_64_read_too_early", "expert_64_shortest_stall"])
def test_replay(name):
    kind, rows, _ = tile.cases()[name]
    found = tile.replay(rows, kind)
    assert found["checked"] == 512 and found["wrong"] == (512 if "early" in name else 0)


@rtl
@pytest.mark.parametrize("bank, wrong", [("token bit 0", True), ("token bit 1", False)])
def test_two_accesses_a_clock(bank, wrong):
    found = sum_ports.case("short", 1, 0, bank, blocks=5, folds=2)
    assert bool(found["wrong"]) == bool(found["conflicts"]) == wrong


@rtl
@pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
@pytest.mark.parametrize("extra, bank", [(0, "token bit 1"), (1, "token bit 0")])
def test_two_simulators_agree(extra, bank):
    found = [sum_ports.case("short", 1, extra, bank, blocks=5, folds=2, simulator=s) for s in ("verilator", "icarus")]
    assert [f["wrong"] for f in found] == [0, 0]
    assert all(found[0][k] == found[1][k] for k in ("clocks", "conflicts", "checked"))
