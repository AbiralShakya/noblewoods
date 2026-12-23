"""The B300 file with borrowed energies: idle counted once, compute at peak inside the card's limit."""
from pathlib import Path

import pytest
import yaml

from vlsr.design import _hardware
from vlsr.spec import hardware_from_dict

FILE = Path(__file__).resolve().parents[1] / "examples/systems/nvidia_b300_sxm6_vllm_graph_energy.yaml"


def test_idle_is_counted_once_and_peak_compute_fits_the_limit():
    hw = hardware_from_dict(_hardware(str(FILE), FILE.parent))
    assert (hw.package.static_power_w, hw.package.power_limit_w) == (182, 1100)
    assert all(not unit.leakage_w for unit in hw.compute)
    assert all(not level.leakage_w for level in hw.memory)
    assert not hw.links["hbm_phy"].leakage_w_per_lane and hw.system.interconnect.idle_w_per_port is None
    tensor = hw.unit("sm_tensor")
    # 160 SMs x 1.9073 GHz x 4,096 MAC per clock x 0.6910 pJ
    peak = 160 * 1.9073486e9 * 4096 * tensor.energy_pj_per_mac["bf16"] * 1e-12
    assert peak == pytest.approx(864, rel=0.01)
    assert 1000 < peak + 182 + 40 < 1100


def test_every_energy_says_where_it_was_borrowed():
    rows = yaml.safe_load(FILE.read_text())["asserted"]
    assert len(rows) > 15 and all(row["source"].startswith("borrowed from the B200") for row in rows.values())
