"""Unit tests of opt-in DRAM power-down / self-refresh states (noblewoods.memory_power_states)."""
import pytest
from noblewoods import memory_power_states as M

CFG = M.parse({"level": "hbm", "refresh_w_share": 0.1, "source": "t", "states": [
    {"name": "pd", "power_ratio": 0.5, "entry_s": 1e-9, "exit_s": 1e-9, "refresh": "kept"},
    {"name": "sr", "power_ratio": 0.1, "entry_s": 1e-8, "exit_s": 1e-6, "refresh": "internal"}]})


def test_state_choice_by_stretch_length():
    # short stretch: only power-down fits; long stretch: self-refresh saves more
    s_short, n_short = M.saving(5e-7, 9.0, 1.0, CFG["states"])
    assert n_short == "pd" and s_short == pytest.approx(9.0 * 0.5 * (5e-7 - 2e-9))
    s_long, n_long = M.saving(1e-3, 9.0, 1.0, CFG["states"])
    assert n_long == "sr" and s_long == pytest.approx((9.0 * 0.9 + 1.0) * (1e-3 - 1.01e-6))
    assert M.saving(1e-9, 9.0, 1.0, CFG["states"]) == (0.0, None)


def test_apply_takes_saving_off_static():
    e = {"static": 1.0}
    s = M.apply(e, [1e-3, 1e-3], [{"memory:hbm": 2e-4}, {}], 2e-3, 10.0, CFG)
    assert s["stretches"] == 1 and s["idle_s"] == pytest.approx(1.8e-3)
    assert e["static"] == pytest.approx(1.0 - s["saved_j"]) and s["saved_j"] > 0
    with pytest.raises(ValueError):
        M.parse({"states": [{"name": "x", "power_ratio": 2, "entry_s": 0, "exit_s": 0, "refresh": "kept"}]})
