"""Unit tests of opt-in array clock gating (noblewoods.array_clock_gating)."""
import pytest
from noblewoods.array_clock_gating import apply, gated_clock_energy, parse

CFG = dict(granularity="pe", gateable_fraction=0.9, enabled_fj_per_cycle=1124.7, gated_fj_per_cycle=132.5,
           gates=1000, area_um2_per_gate=4.0, source="ngspice CLKGATETST_X1 + 98 DFF_X1")


def test_limits():
    c = parse(CFG); r = 132.5 / 1124.7
    assert gated_clock_energy(10.0, 1.0, c) == pytest.approx(10.0)                 # always busy: nothing saved
    assert gated_clock_energy(10.0, 0.0, c) == pytest.approx(10.0 * (0.9 * r + 0.1))
    assert gated_clock_energy(10.0, 0.25, c) == pytest.approx(10.0 * (0.9 * (0.25 + 0.75 * r) + 0.1))
    assert gated_clock_energy(10.0, 3.0, c) == pytest.approx(10.0)                 # busy capped at 1


def test_apply_uses_schedule_busy_time():
    e = {"clock:mxu": 2.0, "static": 1.0}
    s = apply(e, [{"compute:mxu": 0.1, "compute:vpu": 0.5}, {"compute:mxu": 0.1}], 0.8, "mxu", parse(CFG))
    assert s["busy_fraction"] == pytest.approx(0.25) and e["static"] == 1.0
    assert e["clock:mxu"] == pytest.approx(gated_clock_energy(2.0, 0.25, parse(CFG)))
    assert s["area_mm2"] == pytest.approx(0.004)


def test_validation():
    assert parse(None) is None
    for bad in ({**CFG, "gateable_fraction": 1.5}, {**CFG, "gated_fj_per_cycle": 2000.0},
                {k: v for k, v in CFG.items() if k != "source"}, {**CFG, "bogus": 1}):
        with pytest.raises(ValueError):
            parse(bad)


def test_coarse_array_granularity_counts_whole_kernels():
    cfg = parse({**CFG, "granularity": "array"})
    e = {"clock:mxu": 2.0}
    s = apply(e, [{"compute:mxu": 0.1, "memory:hbm": 0.3}, {"compute:vpu": 0.4}], 0.8, "mxu", cfg)
    assert s["busy_fraction"] == pytest.approx(0.3 / 0.8)      # the whole 0.3 s kernel, not its 0.1 s of array work
