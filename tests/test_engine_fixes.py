"""The opt-in corrections of vlsr/accuracy.py: off they change nothing, and on each one does what its evidence says."""
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

from vlsr import accuracy, rack
from vlsr import dram_timing as dt
from vlsr.chipspec import ChipSpecError, compile_chip, runner

REPO = Path(__file__).resolve().parents[1]
CHIP = yaml.safe_load((REPO / "examples/chips/nw45_vlsr.yaml").read_text())
HBM_READS = {"hbm_row_limits": "per_pseudochannel", "hbm_pages": "shared", "hbm_objects": "contiguous",
             "hbm_controller_energy": "by_activation"}
EXPERT = 3 << 20


def hardware(chip=CHIP, **options):
    import vlsr.design as dm
    import vlsr.packaging_compare as pc
    chip = compile_chip({**chip, "accuracy": options} if options else dict(chip))
    path = chip.base_path.with_name("interposer_25d.yaml")
    with runner._design_scope(chip.design_edits):
        d = pc._design(str(path), "decode", "shared", None, 1)
        runner._mutate(d, chip, str((REPO / "examples/chips/qwen4_35b_a3b_config.json").resolve()))
        return dm._load_design_hardware(d["hardware"])


def hbm(**options):
    return next(m for m in hardware(**options).memory if m.name == "hbm")


def share(level, pattern, size=1 << 30):
    if pattern == "stream":
        return dt.dram_bandwidth(level, "stream", stream_bytes=float(size))["fraction_of_rated"]
    return dt.dram_bandwidth(level, "random", row_bytes=float(size), random_allocations=(float(size) * max(64, (1 << 26) // size),))["fraction_of_rated"]


@pytest.fixture(scope="module")
def base():
    return hardware()


# ---------------------------------------------------------------- off by default

def test_off_by_default_and_refused_when_wrong(base):
    assert "accuracy" not in compile_chip(dict(CHIP)).design_edits
    assert all(accuracy.choice(name) is None for name in accuracy.OPTIONS)
    text = json.dumps(base.to_dict(), default=str)
    assert not any(field in text for field in ("weight_arrival", "wave_row_cycles_by_format", "fold_drain_basis", "column_cadence_ns"))
    for bad in ({"weight_load": "fast"}, {"no_such_fix": "on"}, ["weight_load"]):
        with pytest.raises(ChipSpecError):
            compile_chip({**CHIP, "accuracy": bad})
    with accuracy.scope({"weight_load": "skewed"}):
        assert accuracy.choice("weight_load") == "skewed"
    assert accuracy.choice("weight_load") is None


# ---------------------------------------------------------------- weight loading

@pytest.mark.parametrize("rows,columns,per_clock,hop", [(8, 8, 4, 1), (8, 8, 1, 1), (8, 4, 4, 3)])
def test_register_simulation_finds_the_spacing(rows, columns, per_clock, hop):
    from vlsr.derivations.weight_load_sim import least_spacing
    from vlsr.weight_arrival import spacing
    load = rows // per_clock
    assert least_spacing(rows, columns, per_clock, hop, "together")[0] == spacing(columns, per_clock, hop, load)
    assert least_spacing(rows, columns, per_clock, hop, "skewed")[0] == load


@pytest.mark.parametrize("columns,hop,expected", [(64, 1, 95), (32, 3, 125)])
def test_full_size_broadcast_spacing(columns, hop, expected):
    from vlsr.derivations.weight_load_sim import run
    from vlsr.weight_arrival import spacing
    assert spacing(columns, 32, hop, 2) == expected
    starts = [hop * (g * 32 + 31) + columns - 1 - expected for g in range(2)]
    assert run(64, columns, 32, hop, expected, "together", starts, tiles=6).all()
    assert not run(64, columns, 32, hop, expected - 1, "together", starts, tiles=6).all()


def test_gemmini_chain_needs_one_clock_a_row():
    from vlsr.derivations.weight_load_sim import chain
    assert [chain(8, 8, p) for p in (7, 8, 9)] == [False, True, True]


def test_loader_reaches_the_mappers_and_its_registers_are_paid_for(base):
    from vlsr.weight_arrival import delay_words, load_cycles
    now, drawn = base.unit("mxu"), hardware(weight_load="together").unit("mxu")
    assert [load_cycles(u, 64, f) for u in (now, drawn) for f in ("int8", "bf16")] == [2, 2, 95, 125]
    assert drawn.area_mm2 == now.area_mm2 and drawn.energy_pj_per_mac == now.energy_pj_per_mac
    assert delay_words(32, 16, 3) == sum(c + 3 * i for i in range(16) for c in range(32))
    with pytest.raises(ValueError, match="only 840.0 mm"):               # 32 rows a clock: the registers do not fit
        hardware(weight_load="skewed")
    chip = {**CHIP, "compute": {**CHIP["compute"], "arrays": {**CHIP["compute"]["arrays"], "weight_load": {"rows_per_cycle": 16, "mode": "broadcast"}}}}
    plain, skewed = hardware(chip).unit("mxu"), hardware(chip, weight_load="skewed").unit("mxu")
    assert load_cycles(skewed, 64, "bf16") == load_cycles(plain, 64, "bf16") == 4
    bits = 8 * delay_words(64, 16, 1) + 16 * delay_words(32, 16, 3)
    assert (skewed.area_mm2 - plain.area_mm2) / 8 > bits * 4.522e-6       # flip-flops alone, before their placement density
    assert skewed.stationary_write_energy_pj["int8"] > 4 * plain.stationary_write_energy_pj["int8"]
    assert skewed.leakage_w > plain.leakage_w


def test_glitches_and_drain(base):
    now, fixed = base.unit("mxu"), hardware(array_glitches="counted", array_drain="by_format").unit("mxu")
    assert fixed.energy_pj_per_mac["int8"] - now.energy_pj_per_mac["int8"] == pytest.approx(1.4246, abs=1e-3)
    assert fixed.energy_pj_per_mac["bf16"] / now.energy_pj_per_mac["bf16"] == pytest.approx(1.901, abs=1e-3)
    assert fixed.fold_drain_basis == "by_format" and fixed.fill_drain_cycles("bf16") == 224
