"""The advertised A100 module power envelope and its measured module idle."""

import pytest

from vlsr.run import load_hw


def test_module_power_envelope():
    hw = load_hw("nvidia_a100_sxm4_80gb")

    assert hw.package.power_limit_w == 400
    assert hw.package.static_power_w == 78.57
    assert "Yao Table 5.2" in hw.package.source
    # The module idle covers every component; no per-unit leakage is charged beside it.
    assert all(not unit.leakage_w for unit in hw.compute)
    assert all(not level.leakage_w for level in hw.memory)


def test_compute_energies_come_from_the_calibrated_component_model():
    hw = load_hw("nvidia_a100_sxm4_80gb")
    units = {unit.name: unit for unit in hw.compute}
    tensor = units["sm_tensor"]

    # 0.70 pJ per BF16 Tensor Core FLOP, two FLOPs per MAC.
    assert tensor.energy_pj_per_mac["bf16"] == pytest.approx(2 * 0.70)
    # Other formats hold the BF16 Tensor Core power at their own dense peak.
    bf16_w = tensor.energy_pj_per_mac["bf16"] * tensor.peak_macs_per_s("bf16")
    for fmt, energy in tensor.energy_pj_per_mac.items():
        assert energy * tensor.peak_macs_per_s(fmt) == pytest.approx(bf16_w, rel=1e-3)
    assert units["sm_fp32"].energy_pj_per_flop == pytest.approx(12.97)
    # Peak compute plus the charged idle stays inside the module TDP.
    assert bf16_w * 1e-12 + hw.package.static_power_w < hw.package.power_limit_w


def test_labeled_memory_and_link_energy_estimates():
    hw = load_hw("nvidia_a100_sxm4_80gb")
    levels = {level.name: level for level in hw.memory}

    assert levels["smem"].energy_pj_per_bit == pytest.approx(12.72 / 8)
    assert levels["l2"].energy_pj_per_bit == pytest.approx(37.68 / 8)
    assert levels["hbm"].energy_pj_per_bit == pytest.approx(65.3125 / 8 - 1.07 - 1.07 / 16)
    # Yao's 214.03 pJ per sent byte and 10.38 us per ring step cover the GPU-NVSwitch-GPU path; the engine charges a
    # switched transfer per link, and it crosses two.
    assert hw.system.interconnect.topology == "switch"
    assert 2 * hw.system.interconnect.energy_pj_per_bit == pytest.approx(214.03 / 8)
    assert 2 * hw.system.interconnect.latency_us == pytest.approx(10.38)
    unpublished = hw.meta["unpublished_inputs"]
    for path in ("memory.smem.energy_pj_per_bit", "memory.l2.energy_pj_per_bit", "memory.hbm.energy_pj_per_bit",
                 "system.interconnect.energy_pj_per_bit"):
        assert path not in unpublished
