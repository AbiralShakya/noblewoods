"""The weight streams of docs/results/hbm_replay.md: every byte once, spread over the channels, and the stored runs in a sensible order. No Ramulator needed."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("hbm_replay_run", ROOT / "repro/hbm_replay/run.py")      # by path: several studies have a run.py
replay = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = replay
_spec.loader.exec_module(replay)


@pytest.mark.parametrize("chip", ["base", "D"])
def test_eight_experts_are_read_once_each(chip):
    count = 8 * 3 * 1024 * 1024 // 256
    rows = replay.stream(chip, "experts", count)
    assert len(rows) == len({r[4] for r in rows}) == count
    per_channel = [0] * 64
    for r in rows:
        per_channel[r[5]] += 1
    assert set(per_channel) == {count // 64}
    assert len({r[5:] for r in rows}) == count          # no two stripes share a place


def test_arrays_in_step_meet_in_eight_channels():
    first = 128                                          # one round of eight tiles
    assert len({r[5] for r in replay.stream("base", "experts", first, skew=0)}) == 8
    assert len({r[5] for r in replay.stream("base", "experts", first, skew=1)}) == 64


def test_rates():
    given = json.loads((replay.HERE / "inputs.json").read_text())
    rate = lambda chip, bus: 32768 / replay.ideal(chip, "experts", bus) * given[chip]["clock_ghz"] / 1e3
    assert rate("base", True) == pytest.approx(0.68, abs=0.005)
    assert rate("D", True) == pytest.approx(0.90, abs=0.005)


def test_more_buffer_is_never_much_slower():
    runs = {}
    for r in json.loads((replay.HERE / "results.json").read_text())["runs"]:
        *head, size = [x for i, x in enumerate(r["name"].split("|")) if i != 2] + [int(r["name"].split("|")[2])]
        runs.setdefault(tuple(head), []).append((size, r["clocks"]))
    for name, row in runs.items():
        clocks = [c for _, c in sorted(row)]
        assert all(b <= a * 1.005 for a, b in zip(clocks, clocks[1:])), name
