"""The advertised B200 module power envelope."""

from noblewoods.run import load_hw


def test_module_power_envelope():
    hw = load_hw("nvidia_b200")

    assert hw.package.power_limit_w == 1000
    # The measured 182 W bare idle is charged once, with no component leakage beside it.
    assert hw.package.static_power_w == 182
    assert not any(unit.leakage_w for unit in hw.compute) and not any(level.leakage_w for level in hw.memory)
