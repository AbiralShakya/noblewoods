"""HBM4 settings outside the stored Ramulator table (vlsr.hbm4_live)."""
import json
from pathlib import Path

import pytest
import yaml

from vlsr import hbm4_live, hbm_accuracy
from vlsr.chipspec import ChipSpecError, compile_chip, runner

REPO = Path(__file__).resolve().parents[1]


def _hbm(timing="closed_form", **hbm):
    import vlsr.design as dm
    import vlsr.packaging_compare as pc
    from vlsr import accuracy
    spec = yaml.safe_load((REPO / "examples/chips/nw45_vlsr.yaml").read_text())
    spec["memory"]["hbm"].update(hbm, timing=timing)
    chip = compile_chip(spec)
    with runner._design_scope(chip.design_edits), accuracy.scope(chip.design_edits.get("accuracy")):
        d = pc._design(str(chip.base_path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str((REPO / "examples/chips/qwen4_35b_a3b_config.json").resolve()))
        hw = dm._load_design_hardware(d["hardware"] if "hardware" in d else d)
    return next(m for m in hw.memory if m.name == "hbm")


def test_height_and_die_set_capacity_stack_ids_and_refresh(monkeypatch):
    monkeypatch.setattr(hbm4_live, "rows", lambda *a: hbm_accuracy.table()["rows"][:17])
    for dice, gibit, refresh in ((8, 32, 450), (16, 32, 530), (12, 24, 450)):
        level = _hbm("ramulator", stack_dice=dice, die_gibit=gibit)
        record = level.dram_timing
        assert record["instance_capacity_bytes"] == dice * gibit * 2 ** 30 / 8
        assert record["timings_ns"]["tRFC_all"] == refresh
        assert record["organization"]["bank_groups"] == dice // 4 * 2


def test_the_stored_device_never_asks_for_ramulator(monkeypatch):
    def refuse(*a):
        raise AssertionError("ran")
    monkeypatch.setattr(hbm4_live, "rows", refuse)
    assert _hbm("ramulator").dram_timing["simulated"] == _hbm("ramulator", pin_rate_gbps=8, stack_dice=12, die_gibit=32).dram_timing["simulated"]


def test_without_ramulator_it_says_how_to_install_it(monkeypatch, tmp_path):
    monkeypatch.setenv("VLSR_RAMULATOR_HOME", str(tmp_path))
    monkeypatch.setattr(hbm4_live, "folder", lambda: tmp_path / "cache")
    hbm4_live.rows.cache_clear()
    with pytest.raises(hbm4_live.NotInstalled, match="install.sh"):
        hbm4_live.rows(6400, 12, 32, 3)


def test_settings_outside_the_range_are_refused():
    for bad in ({"pin_rate_gbps": 20}, {"stack_dice": 10}, {"die_gibit": 16}):
        with pytest.raises(ChipSpecError, match=next(iter(bad))):
            _hbm(**bad)


@pytest.mark.skipif(hbm4_live.installed() is None, reason="Ramulator is not installed")
@pytest.mark.parametrize("gap", (3, 2))
def test_a_live_run_of_the_stored_device_gives_the_stored_numbers(gap, monkeypatch, tmp_path):
    monkeypatch.setattr(hbm4_live, "folder", lambda: tmp_path)
    hbm4_live.rows.cache_clear()
    live = hbm4_live.rows(*hbm4_live.STORED, gap)
    stored = {r["pattern"]: r for r in hbm_accuracy.table()["rows"]
              if (r["timing"], r["tccdr"], r["mapping"], r["queue"]) == ("ramulator", gap, "page", 128)}
    assert [(r["pattern"], r["share"]) for r in live] == [(r["pattern"], stored[r["pattern"]]["share"]) for r in live]
    assert json.loads(next(tmp_path.iterdir()).read_text()) == live
