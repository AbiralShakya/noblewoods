"""HBM column-spacing and controller-slice knobs (vlsr.hbm_knobs; docs/results/hbm_service_rate.md)."""
import dataclasses
from pathlib import Path

import pytest
import yaml

from vlsr import dram_timing as dt
from vlsr.chipspec import ChipSpecError, compile_chip, runner

REPO = Path(__file__).resolve().parents[1]


def _hbm(**hbm):
    import vlsr.design as dm
    import vlsr.packaging_compare as pc
    spec = yaml.safe_load((REPO / "examples/chips/nw45_final.yaml").read_text())
    spec["memory"]["hbm"].update(hbm)
    chip = compile_chip(spec)
    path = chip.base_path.with_name("interposer_25d.yaml")
    with runner._design_scope(chip.design_edits):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str((REPO / "examples/chips/qwen4_35b_a3b_config.json").resolve()))
        hw = dm._load_design_hardware(d["hardware"] if "hardware" in d else d)
    return next(m for m in hw.memory if m.name == "hbm")


def _fraction(level):
    return dt.dram_bandwidth(level, "stream", stream_bytes=float(1 << 30), include_record_provenance=False)


def test_defaults_reproduce_today_exactly():
    base = _hbm()
    named = _hbm(column_spacing="design_budget", controller_slice="litedram_1x")
    assert dataclasses.asdict(named) == dataclasses.asdict(base)
    assert base.dram_timing["timings_ns"]["tCCD_S"] == 2.0        # 4 command clocks at 0.5 ns


def test_stream_microbenchmark_45_50_90():
    # hand (docs/predictions/hbm_service_rate.md): column cadence 1.0/2.0 x refresh 0.9 = 45 %; controller port
    # 32 B per 2 ns = 50 %; with both lifted, DQ x refresh = 90 %.
    r = _fraction(_hbm())
    assert r["fraction_of_rated"] == pytest.approx(0.45, abs=1e-9) and r["binding"] == "column cadence"
    r = _fraction(_hbm(column_spacing="jedec_hbm3"))
    assert r["fraction_of_rated"] == pytest.approx(0.50, abs=1e-9) and r["binding"] == "controller burst port"
    r = _fraction(_hbm(column_spacing="jedec_hbm3", controller_slice="2x_burst"))
    assert r["fraction_of_rated"] == pytest.approx(0.90, abs=1e-9) and r["binding"] == "DQ burst"


def test_2x_slice_scales_area_and_standby_by_the_stated_estimate():
    base, wide = _hbm(), _hbm(controller_slice="2x_burst")
    assert wide.controller_pipeline["area_mm2"] == pytest.approx(1.5 * base.controller_pipeline["area_mm2"])
    assert wide.controller_pipeline["standby_w"] == pytest.approx(1.5 * base.controller_pipeline["standby_w"])
    assert wide.controller_pipeline["activity_pj_per_burst"] == base.controller_pipeline["activity_pj_per_burst"]
    assert "ESTIMATE" in wide.assumptions["controller_pipeline.controller_slice"]


def test_unknown_values_refused():
    spec = yaml.safe_load((REPO / "examples/chips/nw45_final.yaml").read_text())
    spec["memory"]["hbm"]["column_spacing"] = "fast"
    with pytest.raises(ChipSpecError, match="column_spacing"):
        compile_chip(spec)
