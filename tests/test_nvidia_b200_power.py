"""The advertised B200 module power envelope."""

from noblewoods.run import load_hw


def test_module_power_envelope():
    hw = load_hw("nvidia_b200")

    assert hw.package.power_limit_w == 1000
    assert hw.package.static_power_w is None
