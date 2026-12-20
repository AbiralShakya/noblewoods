"""Unit tests of opt-in array power modes (noblewoods.array_power_modes)."""
import pytest
from noblewoods import array_power_modes as A

CFG = dict(mode="race_to_idle", t_breakeven_s=1.0, wake_s=0.5, off_ratio=0.0, header_area_um2_per_array=80,
           v_nom=1.1, vt=0.35, alpha=1.3, v_min=0.7, dibl_sigma=0.1, n_vt=0.039, source="test")


def test_stretches_merge_idle_tails_and_free_kernels():
    assert A.idle_stretches([2, 1, 1, 3], [1, 0, 0, 3]) == [3]          # tail 1 + two free kernels
    assert A.idle_stretches([2, 2], [2, 1]) == [1]


def test_race_to_idle_gates_only_long_stretches():
    e = {"clock:mxu": 10.0, "compute:mxu": 1.0, "static": 5.0}
    s = A.apply(e, [{}, {}, {}], [1, 3, 1], [{"compute:mxu": 1}, {}, {"compute:mxu": 0.5}], 5.0, "mxu", 2.0,
                clock_w_ungated=2.0, gate_ratio=0.1, gateable=1.0, arrays=8, cfg=A.parse(CFG))
    # stretches: [3, 0.5]; the 3 s one is gated: leak saved 2 W x 3 s - 1 wake x 2 W x 1 s = 4 J
    assert s["gated_stretches"] == 1 and e["static"] == pytest.approx(1.0)
    assert e["clock:mxu"] == pytest.approx(2.0 * (1.5 + 0.1 * 0.5))


def test_dvfs_voltage_and_energy():
    c = A.parse({**CFG, "mode": "dvfs"})
    assert A.voltage_for_slowdown(1.0, c) == pytest.approx(1.1, abs=1e-6)
    v = A.voltage_for_slowdown(0.5, c)
    assert 0.7 <= v < 1.1 and A.delay(v, c) == pytest.approx(2 * A.delay(1.1, c), rel=1e-3) or v == 0.7
    e = {"clock:mxu": 10.0, "compute:mxu": 4.0, "static": 5.0}
    A.apply(e, [{"compute:mxu": 4.0}], [2.0], [{"compute:mxu": 1.0}], 2.0, "mxu", 1.0,
            clock_w_ungated=2.0, gate_ratio=0.1, gateable=1.0, arrays=8, cfg=c)
    r2 = (v / 1.1) ** 2
    assert e["compute:mxu"] == pytest.approx(4.0 * r2) and e["clock:mxu"] == pytest.approx(2.0 * 1.0 * r2)
    assert e["static"] < 5.0


def test_validation():
    with pytest.raises(ValueError):
        A.parse({**CFG, "mode": "nap"})
    with pytest.raises(ValueError):
        A.parse({**CFG, "v_min": 0.2})
