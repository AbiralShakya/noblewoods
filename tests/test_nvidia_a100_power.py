"""The advertised A100 module power envelope."""

from noblewoods.run import load_hw


def test_module_power_envelope():
    hw = load_hw("nvidia_a100_sxm4_80gb")

    assert hw.package.power_limit_w == 400
    assert hw.package.static_power_w is None
